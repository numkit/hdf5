// src/hdf5_low_h5o.cpp
//
// Low-level HDF5 `H5O` Object operations (20/20) and deep object copy engine.

#include "hdf5_low_helpers.hpp"
#include <numkit/value/struct_ops.hpp>
#include <keel/array.h>

namespace numkit::hdf5::low {

keel::hdf5::Addr extractPayloadObjectAddr(const H5IdPayload &p, keel::StringRef fnName)
{
    if (!p.fileBox || !p.fileBox->file.is_open()) {
        throwH5Error(fnName, "identifier is not associated with an open HDF5 file", "noFile");
    }
    switch (p.kind) {
        case H5IdKind::File:     return p.fileBox->file.root().addr();
        case H5IdKind::Group:    return p.group.addr();
        case H5IdKind::Dataset:  return p.dataset.addr();
        case H5IdKind::Datatype:
            if (p.isCommittedType) return p.committedType.addr();
            break;
        default: break;
    }
    throwH5Error(fnName, "expected an H5F, H5G, H5D, or committed H5T object identifier", "badObjectId");
}

Value wrapOpenedObjectAtAddr(keel::Arc<SharedFileBox> fbox, keel::hdf5::Addr addr, keel::String objPath,
                             keel::Allocator *mr, keel::StringRef fnName)
{
    auto oi = fbox->file.deref_info(keel::hdf5::ObjectRef{addr});
    if (!oi.is_ok()) throwFromKeelError(fnName, oi.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->fileBox = fbox;
    hp->objPath = keel::move(objPath);
    if (oi->type == keel::hdf5::ObjectType::Group) {
        hp->kind = H5IdKind::Group;
        hp->group = fbox->file.deref_group(keel::hdf5::ObjectRef{addr}).value();
    } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
        hp->kind = H5IdKind::Dataset;
        hp->dataset = fbox->file.deref_dataset(keel::hdf5::ObjectRef{addr}).value();
    } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
        hp->kind = H5IdKind::Datatype;
        hp->isCommittedType = true;
        hp->typeLocked = true;
        hp->committedType = fbox->file.deref_datatype(keel::hdf5::ObjectRef{addr}).value();
        hp->datatype = hp->committedType.datatype(mr).value();
    } else {
        throwH5Error(fnName, "unsupported HDF5 object type");
    }
    return wrapH5Payload(keel::move(hp), mr);
}

namespace {

template <class SrcOwner, class DstOwner>
void copyObjectAttributes(const SrcOwner &src, DstOwner &dst, keel::Allocator *mr, keel::StringRef fnName)
{
    auto names = src.list_attributes(keel::hdf5::IndexField::CreationOrder, keel::hdf5::IterOrder::Increasing, mr);
    if (!names.is_ok()) return;
    for (keel::usize i = 0; i < names->size(); ++i) {
        auto sa = src.open_attribute((*names)[i].as_ref(), mr);
        if (!sa.is_ok()) continue;
        auto da = dst.create_attribute((*names)[i].as_ref(), sa->datatype(), sa->dataspace(), {}, mr);
        if (!da.is_ok()) throwFromKeelError(fnName, da.error());

        if (sa->datatype().is_vlen_string()) {
            if (auto strs = sa->read_strings(mr); strs.is_ok()) {
                keel::Array<keel::StringRef> refs(mr);
                refs.reserve(strs->size());
                for (keel::usize k = 0; k < strs->size(); ++k) refs.push_back((*strs)[k].as_ref());
                keel::discard(da->write_strings(refs.as_ref()));
            }
        } else if (sa->datatype().kind == keel::hdf5::TypeClass::VarLen) {
            if (auto seqs = sa->read_vlen_sequences(mr); seqs.is_ok()) {
                keel::Array<keel::ByteRef> refs(mr);
                refs.reserve(seqs->size());
                for (keel::usize k = 0; k < seqs->size(); ++k) refs.push_back((*seqs)[k].as_ref());
                keel::discard(da->write_vlen_sequences(refs.as_ref()));
            }
        } else {
            if (auto raw = sa->read_raw(mr); raw.is_ok()) {
                keel::discard(da->write_raw(raw->as_ref()));
            }
        }
    }
}

void copyCommentIfAny(keel::hdf5::File &srcFile, keel::hdf5::Addr srcAddr, keel::hdf5::File &dstFile,
                      keel::hdf5::Addr dstAddr, keel::Allocator *mr)
{
    if (auto c = srcFile.get_object_comment(srcAddr, mr); c.is_ok() && !c->empty()) {
        keel::discard(dstFile.set_object_comment(dstAddr, c->as_ref()));
    }
}

bool containsObjAddr(keel::ArrayRef<const keel::hdf5::Addr> list, keel::hdf5::Addr a) noexcept
{
    for (keel::usize i = 0; i < list.size(); ++i) {
        if (list[i] == a) return true;
    }
    return false;
}

} // namespace

void copyObjectAtAddr(keel::hdf5::File &srcFile, keel::hdf5::Addr srcAddr, keel::hdf5::File &dstFile,
                      keel::hdf5::Group &dstParent, keel::StringRef dstName, const keel::hdf5::LinkCreateProps &lcpl,
                      keel::u32 copyFlags, keel::Array<CopiedAddrEntry> &copied, keel::Allocator *mr,
                      keel::StringRef fnName)
{
    for (keel::usize i = 0; i < copied.size(); ++i) {
        if (copied[i].srcAddr == srcAddr) {
            auto err = dstParent.create_hard_link(dstName, copied[i].dstParent, copied[i].dstName.as_ref(), lcpl);
            if (err.is_err()) throwFromKeelError(fnName, err);
            return;
        }
    }

    auto oi = srcFile.deref_info(keel::hdf5::ObjectRef{srcAddr});
    if (!oi.is_ok()) throwFromKeelError(fnName, oi.error());

    const bool copyAttrs = ((copyFlags & 0x0010u) == 0u);
    const bool shallow = ((copyFlags & 0x0001u) != 0u);
    const bool expandSoft = ((copyFlags & 0x0002u) != 0u);

    if (oi->type == keel::hdf5::ObjectType::Dataset) {
        auto srcDs = srcFile.deref_dataset(keel::hdf5::ObjectRef{srcAddr});
        if (!srcDs.is_ok()) throwFromKeelError(fnName, srcDs.error());
        auto dt = srcDs->datatype(mr);
        auto sp = srcDs->dataspace(mr);
        auto di = srcDs->info(mr);
        if (!dt.is_ok() || !sp.is_ok() || !di.is_ok()) throwH5Error(fnName, "failed to inspect source dataset");

        keel::hdf5::DatasetCreateProps dcpl(mr);
        dcpl.layout = di->layout;
        dcpl.chunk_dims = di->chunk_dims.clone(mr);
        dcpl.filters = di->filters.clone(mr);
        if (di->has_string_fill_value) {
            dcpl.set_fill_value_string(di->string_fill_value.as_ref());
        } else {
            dcpl.fill_value = di->fill_value.clone(mr);
            dcpl.has_explicit_fill_value = di->has_fill_value;
        }
        dcpl.fill_time = di->fill_time;
        dcpl.alloc_time = di->alloc_time;
        for (keel::usize i = 0; i < di->external_segments.size(); ++i) {
            dcpl.external_segments.push_back(di->external_segments[i].clone(mr));
        }
        for (keel::usize i = 0; i < di->virtual_mappings.size(); ++i) {
            dcpl.virtual_mappings.push_back(di->virtual_mappings[i].clone(mr));
        }

        auto dstDs = dstParent.create_dataset(dstName, *dt, *sp, lcpl, dcpl);
        if (!dstDs.is_ok()) throwFromKeelError(fnName, dstDs.error(), dstName);

        CopiedAddrEntry ce(mr);
        ce.srcAddr = srcAddr;
        ce.dstParent = dstFile.deref_group(keel::hdf5::ObjectRef{dstParent.addr()}).value();
        ce.dstName = keel::String::from(dstName, mr);
        copied.push_back(keel::move(ce));

        if (dt->is_vlen_string()) {
            if (auto strs = srcDs->read_all_strings(mr); strs.is_ok()) {
                keel::Array<keel::StringRef> refs(mr);
                refs.reserve(strs->size());
                for (keel::usize k = 0; k < strs->size(); ++k) refs.push_back((*strs)[k].as_ref());
                auto werr = dstDs->write_strings(*sp, refs.as_ref());
                if (werr.is_err()) throwFromKeelError(fnName, werr);
            }
        } else if (dt->kind == keel::hdf5::TypeClass::VarLen) {
            if (auto seqs = srcDs->read_vlen_sequences(*sp, mr); seqs.is_ok()) {
                keel::Array<keel::ByteRef> refs(mr);
                refs.reserve(seqs->size());
                for (keel::usize k = 0; k < seqs->size(); ++k) refs.push_back((*seqs)[k].as_ref());
                auto werr = dstDs->write_vlen_sequences(*sp, refs.as_ref());
                if (werr.is_err()) throwFromKeelError(fnName, werr);
            }
        } else if (di->layout != keel::hdf5::LayoutClass::Virtual &&
                   (di->allocated_bytes > 0u || di->layout == keel::hdf5::LayoutClass::Compact)) {
            if (auto raw = srcDs->read_all_raw(mr); raw.is_ok() && !raw->empty()) {
                auto werr = dstDs->write_all_raw(raw->as_ref());
                if (werr.is_err()) throwFromKeelError(fnName, werr);
            }
        }

        if (copyAttrs) copyObjectAttributes(*srcDs, *dstDs, mr, fnName);
        copyCommentIfAny(srcFile, srcAddr, dstFile, dstDs->addr(), mr);
        return;
    }

    if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
        auto srcDtObj = srcFile.deref_datatype(keel::hdf5::ObjectRef{srcAddr});
        if (!srcDtObj.is_ok()) throwFromKeelError(fnName, srcDtObj.error());
        auto dt = srcDtObj->datatype(mr);
        if (!dt.is_ok()) throwFromKeelError(fnName, dt.error());
        auto dstDtObj = dstParent.commit_datatype(dstName, *dt, lcpl);
        if (!dstDtObj.is_ok()) throwFromKeelError(fnName, dstDtObj.error(), dstName);

        CopiedAddrEntry ce(mr);
        ce.srcAddr = srcAddr;
        ce.dstParent = dstFile.deref_group(keel::hdf5::ObjectRef{dstParent.addr()}).value();
        ce.dstName = keel::String::from(dstName, mr);
        copied.push_back(keel::move(ce));

        if (copyAttrs) copyObjectAttributes(*srcDtObj, *dstDtObj, mr, fnName);
        copyCommentIfAny(srcFile, srcAddr, dstFile, dstDtObj->addr(), mr);
        return;
    }

    if (oi->type == keel::hdf5::ObjectType::Group) {
        auto srcGrp = srcFile.deref_group(keel::hdf5::ObjectRef{srcAddr});
        if (!srcGrp.is_ok()) throwFromKeelError(fnName, srcGrp.error());
        auto dstGrp = dstParent.create_group(dstName, lcpl);
        if (!dstGrp.is_ok()) throwFromKeelError(fnName, dstGrp.error(), dstName);

        CopiedAddrEntry ce(mr);
        ce.srcAddr = srcAddr;
        ce.dstParent = dstFile.deref_group(keel::hdf5::ObjectRef{dstParent.addr()}).value();
        ce.dstName = keel::String::from(dstName, mr);
        copied.push_back(keel::move(ce));

        if (copyAttrs) copyObjectAttributes(*srcGrp, *dstGrp, mr, fnName);
        copyCommentIfAny(srcFile, srcAddr, dstFile, dstGrp->addr(), mr);

        if (!shallow) {
            auto links = srcGrp->list_links(keel::hdf5::IndexField::CreationOrder, keel::hdf5::IterOrder::Increasing, mr);
            if (links.is_ok()) {
                const keel::hdf5::LinkCreateProps childLcpl{};
                for (keel::usize i = 0; i < links->size(); ++i) {
                    const auto &li = (*links)[i];
                    if (li.type == keel::hdf5::LinkType::Soft) {
                        if (expandSoft) {
                            if (auto coi = srcGrp->child_object_info(li.name.as_ref()); coi.is_ok()) {
                                copyObjectAtAddr(srcFile, coi->addr, dstFile, *dstGrp, li.name.as_ref(), childLcpl,
                                                 copyFlags, copied, mr, fnName);
                                continue;
                            }
                        }
                        keel::discard(dstGrp->create_soft_link(li.name.as_ref(), li.soft_target.as_ref(), childLcpl));
                    } else if (li.type == keel::hdf5::LinkType::External) {
                        keel::discard(dstGrp->create_external_link(li.name.as_ref(), li.ext_file.as_ref(),
                                                           li.ext_object_path.as_ref(), childLcpl));
                    } else if (li.type == keel::hdf5::LinkType::Hard) {
                        copyObjectAtAddr(srcFile, li.target_addr, dstFile, *dstGrp, li.name.as_ref(), childLcpl,
                                         copyFlags, copied, mr, fnName);
                    }
                }
            }
        }
        return;
    }

    throwH5Error(fnName, "unsupported source HDF5 object type for copy");
}

namespace {

void h5o_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5O.open");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5O.open", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5O.open", /*followLeafMount=*/true, mr);

    auto oi = (tgt.relPath.empty() || tgt.relPath == ".") ? tgt.baseGroup.object_info()
                                                          : tgt.baseGroup.child_object_info(tgt.relPath.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5O.open", oi.error(), name.as_ref());
    outs[0] = wrapOpenedObjectAtAddr(keel::move(tgt.fileBox), oi->addr, keel::move(tgt.fullLogicalPath), mr,
                                     "H5O.open");
}

void h5o_open_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 5u, 6u, "H5O.open_by_idx");
    auto *mr = ctx.engine->allocator();
    keel::String basePath(mr);
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5O.open_by_idx", &basePath);
    const keel::String grpName = requireScalarText(args[1], "H5O.open_by_idx", "group_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5O.open_by_idx"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5O.open_by_idx"));
    const keel::usize n = keel::as<keel::usize>(args[4].toScalar());

    keel::hdf5::Group sub(keel::move(baseGrp));
    keel::String grpFullPath = joinH5ObjectPath(basePath.as_ref(), grpName.as_ref(), mr);
    if (!grpName.empty() && grpName != ".") {
        auto gRes = sub.open_group(grpName.as_ref());
        if (!gRes.is_ok()) throwFromKeelError("H5O.open_by_idx", gRes.error(), grpName.as_ref());
        sub = keel::move(*gRes);
    }

    auto links = sub.list_links(idxField, order, mr);
    if (!links.is_ok() || n >= links->size()) throwH5Error("H5O.open_by_idx", "object index out of range");
    const keel::String &linkName = (*links)[n].name;
    auto oi = sub.child_object_info(linkName.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5O.open_by_idx", oi.error(), linkName.as_ref());

    outs[0] = wrapOpenedObjectAtAddr(keel::move(fbox), oi->addr,
                                     joinH5ObjectPath(grpFullPath.as_ref(), linkName.as_ref(), mr), mr,
                                     "H5O.open_by_idx");
}

void h5o_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5O.close");
    requireValidH5Id(args[0], "H5O.close").closeNow();
}

void h5o_link(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 5u, "H5O.link");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &obj = requireValidH5Id(args[0], "H5O.link");
    const keel::hdf5::Addr objAddr = extractPayloadObjectAddr(obj, "H5O.link");
    auto [dstBox, dstGrp] = resolveGroupLocation(args[1], "H5O.link");
    if (dstBox.get() != obj.fileBox.get()) {
        throwH5Error("H5O.link", "hard links cannot cross HDF5 files", "crossFileLink");
    }
    const keel::String newName = requireScalarText(args[2], "H5O.link", "new_link_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 4u) {
        if (const auto *lp = resolveOptionalPlist(args[3], PListKind::LinkCreate, "H5O.link")) lcpl = lp->lcpl;
    }

    keel::String existingPath = obj.objPath.clone(mr);
    if (existingPath.empty()) {
        if (auto nm = obj.fileBox->file.get_object_name(objAddr, mr); nm.is_ok()) {
            existingPath = keel::move(*nm);
        }
    }
    if (existingPath.empty()) throwH5Error("H5O.link", "unable to resolve path for target object");

    auto rootGrp = obj.fileBox->file.root();
    keel::StringRef relFromRoot = existingPath.as_ref();
    if (!relFromRoot.empty() && relFromRoot[0] == '/') relFromRoot = relFromRoot.substr(1u);
    auto err = dstGrp.create_hard_link(newName.as_ref(), rootGrp, relFromRoot.empty() ? "." : relFromRoot, lcpl);
    if (err.is_err()) throwFromKeelError("H5O.link", err);
}

void h5o_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 6u, "H5O.copy");
    auto *mr = ctx.engine->allocator();
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5O.copy");
    const keel::String srcName = requireScalarText(args[1], "H5O.copy", "src_name");
    auto [dstBox, dstGrp] = resolveGroupLocation(args[2], "H5O.copy");
    const keel::String dstName = requireScalarText(args[3], "H5O.copy", "dst_name");

    keel::u32 copyFlags = 0u;
    if (args.size() >= 5u) {
        if (const auto *cp = resolveOptionalPlist(args[4], PListKind::ObjectCopy, "H5O.copy")) {
            copyFlags = cp->copyObjectFlags;
        }
    }
    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 6u) {
        if (const auto *lp = resolveOptionalPlist(args[5], PListKind::LinkCreate, "H5O.copy")) lcpl = lp->lcpl;
    }

    auto oi = (srcName.empty() || srcName == ".") ? srcGrp.object_info() : srcGrp.child_object_info(srcName.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5O.copy", oi.error(), srcName.as_ref());

    keel::Array<CopiedAddrEntry> copied(mr);
    copyObjectAtAddr(srcBox->file, oi->addr, dstBox->file, dstGrp, dstName.as_ref(), lcpl, copyFlags, copied, mr,
                     "H5O.copy");
}

void buildH5OInfoValue(H5IdPayload &p, keel::MutArrayRef<Value> outs, CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    keel::Result<keel::hdf5::ObjectInfo> oi = keel::Error{keel::ErrorCode::InvalidArgument, 0};
    if (p.kind == H5IdKind::Group) oi = p.group.object_info();
    else if (p.kind == H5IdKind::Dataset) oi = p.dataset.object_info();
    else if (p.kind == H5IdKind::Datatype && p.isCommittedType) oi = p.committedType.object_info();
    else if (p.kind == H5IdKind::File) oi = p.fileBox->file.root().object_info();
    if (!oi.is_ok()) throwFromKeelError(fnName, oi.error());

    keel::i32 h5oType = -1;
    if (oi->type == keel::hdf5::ObjectType::Group) h5oType = 0;
    else if (oi->type == keel::hdf5::ObjectType::Dataset) h5oType = 1;
    else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) h5oType = 2;

    Value hdrSt = numkit::structs::create(mr);
    numkit::structs::setField(hdrSt, 0, "version", Value::scalar(keel::as<keel::f64>(oi->ohdr_version), mr));
    numkit::structs::setField(hdrSt, 0, "nmesgs", Value::scalar(4.0, mr));
    numkit::structs::setField(hdrSt, 0, "nchunks", Value::scalar(1.0, mr));
    numkit::structs::setField(hdrSt, 0, "flags", Value::scalar(0.0, mr));

    Value st = numkit::structs::create(mr);
    numkit::structs::setField(st, 0, "fileno", Value::scalar(0.0, mr));
    numkit::structs::setField(st, 0, "addr", Value::scalar(keel::as<keel::f64>(oi->addr), mr));
    numkit::structs::setField(st, 0, "type", Value::scalar(keel::as<keel::f64>(h5oType), mr));
    numkit::structs::setField(st, 0, "rc", Value::scalar(keel::as<keel::f64>(oi->ref_count), mr));
    numkit::structs::setField(st, 0, "num_attrs", Value::scalar(keel::as<keel::f64>(oi->num_attrs), mr));
    numkit::structs::setField(st, 0, "atime", Value::scalar(keel::as<keel::f64>(oi->atime), mr));
    numkit::structs::setField(st, 0, "mtime", Value::scalar(keel::as<keel::f64>(oi->mtime), mr));
    numkit::structs::setField(st, 0, "ctime", Value::scalar(keel::as<keel::f64>(oi->ctime), mr));
    numkit::structs::setField(st, 0, "btime", Value::scalar(keel::as<keel::f64>(oi->btime), mr));
    numkit::structs::setField(st, 0, "hdr", keel::move(hdrSt));
    outs[0] = keel::move(st);
}

void h5o_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 2u, "H5O.get_info");
    if (args.size() == 2u) keel::discard(resolveConstOrInt(args[1], "H5O.get_info"));
    buildH5OInfoValue(requireValidH5Id(args[0], "H5O.get_info"), outs, ctx, "H5O.get_info");
}

void h5o_get_info2(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 2u, "H5O.get_info2");
    if (args.size() == 2u) keel::discard(resolveConstOrInt(args[1], "H5O.get_info2"));
    buildH5OInfoValue(requireValidH5Id(args[0], "H5O.get_info2"), outs, ctx, "H5O.get_info2");
}

void h5o_set_comment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5O.set_comment");
    H5IdPayload &p = requireValidH5Id(args[0], "H5O.set_comment");
    const keel::hdf5::Addr addr = extractPayloadObjectAddr(p, "H5O.set_comment");
    const keel::String comment = args[1].isEmpty() ? keel::String{} : requireScalarText(args[1], "H5O.set_comment", "comment");
    auto err = p.fileBox->file.set_object_comment(addr, comment.as_ref());
    if (err.is_err()) throwFromKeelError("H5O.set_comment", err);
}

void h5o_get_comment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5O.get_comment");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5O.get_comment");
    const keel::hdf5::Addr addr = extractPayloadObjectAddr(p, "H5O.get_comment");
    auto cRes = p.fileBox->file.get_object_comment(addr, mr);
    if (!cRes.is_ok()) throwFromKeelError("H5O.get_comment", cRes.error());
    outs[0] = Value::fromString(cRes->as_ref(), mr);
}

void h5o_set_comment_by_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 4u, "H5O.set_comment_by_name");
    H5IdPayload &loc = requireValidH5Id(args[0], "H5O.set_comment_by_name");
    const keel::String name = requireScalarText(args[1], "H5O.set_comment_by_name", "name");
    const keel::String comment =
        args[2].isEmpty() ? keel::String{} : requireScalarText(args[2], "H5O.set_comment_by_name", "comment");
    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (name.empty() || name == ".") {
        addr = extractPayloadObjectAddr(loc, "H5O.set_comment_by_name");
    } else {
        auto [fbox, grp] = resolveGroupLocation(args[0], "H5O.set_comment_by_name");
        keel::unused(fbox);
        auto oi = grp.child_object_info(name.as_ref());
        if (!oi.is_ok()) throwFromKeelError("H5O.set_comment_by_name", oi.error(), name.as_ref());
        addr = oi->addr;
    }
    auto err = loc.fileBox->file.set_object_comment(addr, comment.as_ref());
    if (err.is_err()) throwFromKeelError("H5O.set_comment_by_name", err);
}

void h5o_get_comment_by_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5O.get_comment_by_name");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5O.get_comment_by_name");
    const keel::String name = requireScalarText(args[1], "H5O.get_comment_by_name", "name");
    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (name.empty() || name == ".") {
        addr = extractPayloadObjectAddr(loc, "H5O.get_comment_by_name");
    } else {
        auto [fbox, grp] = resolveGroupLocation(args[0], "H5O.get_comment_by_name");
        keel::unused(fbox);
        auto oi = grp.child_object_info(name.as_ref());
        if (!oi.is_ok()) throwFromKeelError("H5O.get_comment_by_name", oi.error(), name.as_ref());
        addr = oi->addr;
    }
    auto cRes = loc.fileBox->file.get_object_comment(addr, mr);
    if (!cRes.is_ok()) throwFromKeelError("H5O.get_comment_by_name", cRes.error());
    outs[0] = Value::fromString(cRes->as_ref(), mr);
}

void h5o_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5O.flush");
    H5IdPayload &p = requireValidH5Id(args[0], "H5O.flush");
    if (p.fileBox && p.fileBox->file.is_open()) {
        auto err = p.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5O.flush", err);
    }
}

void h5o_refresh(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5O.refresh");
    keel::discard(requireValidH5Id(args[0], "H5O.refresh"));
}

void h5o_disable_mdc_flushes(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5O.disable_mdc_flushes");
    requireValidH5Id(args[0], "H5O.disable_mdc_flushes").mdcFlushesDisabled = true;
}

void h5o_enable_mdc_flushes(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5O.enable_mdc_flushes");
    requireValidH5Id(args[0], "H5O.enable_mdc_flushes").mdcFlushesDisabled = false;
}

void h5o_are_mdc_flushes_disabled(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                  CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5O.are_mdc_flushes_disabled");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5O.are_mdc_flushes_disabled");
    outs[0] = Value::logicalScalar(p.mdcFlushesDisabled, ctx.engine->allocator());
}

keel::f64 visitObjectsDfs(keel::hdf5::File &file, keel::hdf5::Addr objAddr, keel::StringRef relPath,
                          keel::hdf5::IndexField idxField, keel::hdf5::IterOrder order, const Value &rootObjIdVal,
                          const Value &cbHandle, Value &opData, keel::Array<keel::hdf5::Addr> &visitedObjects,
                          CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    if (containsObjAddr(visitedObjects.as_ref(), objAddr)) return 0.0;
    visitedObjects.push_back(objAddr);

    Value cbArgs[3] = {rootObjIdVal, Value::fromString(relPath, mr), opData};
    auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 3u), 2u, ctx.env);
    keel::f64 status = (!cbOuts.empty()) ? cbOuts[0].toScalar() : 0.0;
    if (cbOuts.size() >= 2u) opData = cbOuts[1];
    if (status < 0.0) throwH5Error(fnName, "callback returned negative status");
    if (status > 0.0) return status;

    auto oi = file.deref_info(keel::hdf5::ObjectRef{objAddr});
    if (!oi.is_ok() || oi->type != keel::hdf5::ObjectType::Group) return 0.0;

    auto grp = file.deref_group(keel::hdf5::ObjectRef{objAddr});
    if (!grp.is_ok()) return 0.0;
    auto links = grp->list_links(idxField, order, mr);
    if (!links.is_ok()) return 0.0;

    for (keel::usize i = 0; i < links->size(); ++i) {
        const auto &li = (*links)[i];
        if (li.type != keel::hdf5::LinkType::Hard) continue;
        keel::String childRel(mr);
        if (relPath != "." && !relPath.empty()) {
            childRel.append(relPath);
            childRel.push_back('/');
        }
        childRel.append(li.name.as_ref());
        status = visitObjectsDfs(file, li.target_addr, childRel.as_ref(), idxField, order, rootObjIdVal, cbHandle,
                                 opData, visitedObjects, ctx, fnName);
        if (status != 0.0) return status;
    }
    return 0.0;
}

void runObjectVisitImpl(const Value &objVal, keel::StringRef optChildName, const Value &idxVal, const Value &ordVal,
                        const Value &cbHandle, Value opData, keel::usize nargout, keel::MutArrayRef<Value> outs,
                        CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(objVal, fnName);
    if (!p.fileBox || !p.fileBox->file.is_open()) throwH5Error(fnName, "file is closed");

    const auto idxField = toIndexField(resolveConstOrInt(idxVal, fnName));
    const auto order = toIterOrder(resolveConstOrInt(ordVal, fnName));

    keel::hdf5::Addr startAddr = keel::hdf5::kUndefAddr;
    if (optChildName.empty() || optChildName == ".") {
        startAddr = extractPayloadObjectAddr(p, fnName);
    } else {
        auto [fbox, baseGrp] = resolveGroupLocation(objVal, fnName);
        keel::unused(fbox);
        auto oi = baseGrp.child_object_info(optChildName);
        if (!oi.is_ok()) throwFromKeelError(fnName, oi.error(), optChildName);
        startAddr = oi->addr;
    }

    Value startHandleVal = wrapOpenedObjectAtAddr(p.fileBox, startAddr, keel::String::from("", mr), mr, fnName);
    keel::Array<keel::hdf5::Addr> visited(mr);
    const keel::f64 status =
        visitObjectsDfs(p.fileBox->file, startAddr, ".", idxField, order, startHandleVal, cbHandle, opData, visited,
                        ctx, fnName);
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = keel::move(opData);
}

void h5o_visit(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 5u, "H5O.visit");
    Value opData = (args.size() >= 5u) ? args[4] : Value::Empty;
    runObjectVisitImpl(args[0], ".", args[1], args[2], args[3], keel::move(opData), nargout, outs, ctx, "H5O.visit");
}

void h5o_visit2(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 6u, "H5O.visit2");
    Value opData = (args.size() >= 5u) ? args[4] : Value::Empty;
    if (args.size() >= 6u) keel::discard(resolveConstOrInt(args[5], "H5O.visit2"));
    runObjectVisitImpl(args[0], ".", args[1], args[2], args[3], keel::move(opData), nargout, outs, ctx, "H5O.visit2");
}

void h5o_visit_by_name(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 5u, 7u, "H5O.visit_by_name");
    const keel::String nm = requireScalarText(args[1], "H5O.visit_by_name", "obj_name");
    Value opData = (args.size() >= 6u) ? args[5] : Value::Empty;
    runObjectVisitImpl(args[0], nm.as_ref(), args[2], args[3], args[4], keel::move(opData), nargout, outs, ctx,
                       "H5O.visit_by_name");
}

void h5o_visit_by_name2(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                        CallContext &ctx)
{
    checkH5Nargin(args.size(), 5u, 8u, "H5O.visit_by_name2");
    const keel::String nm = requireScalarText(args[1], "H5O.visit_by_name2", "obj_name");
    Value opData = (args.size() >= 6u) ? args[5] : Value::Empty;
    if (args.size() >= 7u) keel::discard(resolveConstOrInt(args[6], "H5O.visit_by_name2"));
    runObjectVisitImpl(args[0], nm.as_ref(), args[2], args[3], args[4], keel::move(opData), nargout, outs, ctx,
                       "H5O.visit_by_name2");
}

constexpr BuiltinEntry kH5oEntries[] = {
    {"H5O.open",                    &h5o_open},
    {"H5O.open_by_idx",             &h5o_open_by_idx},
    {"H5O.close",                   &h5o_close},
    {"H5O.link",                    &h5o_link},
    {"H5O.copy",                    &h5o_copy},
    {"H5O.get_info",                &h5o_get_info},
    {"H5O.get_info2",               &h5o_get_info2},
    {"H5O.set_comment",             &h5o_set_comment},
    {"H5O.get_comment",             &h5o_get_comment},
    {"H5O.set_comment_by_name",     &h5o_set_comment_by_name},
    {"H5O.get_comment_by_name",     &h5o_get_comment_by_name},
    {"H5O.flush",                   &h5o_flush},
    {"H5O.refresh",                 &h5o_refresh},
    {"H5O.disable_mdc_flushes",     &h5o_disable_mdc_flushes},
    {"H5O.enable_mdc_flushes",      &h5o_enable_mdc_flushes},
    {"H5O.are_mdc_flushes_disabled",&h5o_are_mdc_flushes_disabled},
    {"H5O.visit",                   &h5o_visit},
    {"H5O.visit2",                  &h5o_visit2},
    {"H5O.visit_by_name",           &h5o_visit_by_name},
    {"H5O.visit_by_name2",          &h5o_visit_by_name2},
};

} // namespace

void registerHdf5LowH5o(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5oEntries, sizeof(kH5oEntries) / sizeof(kH5oEntries[0])));
}

} // namespace numkit::hdf5::low
