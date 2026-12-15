// src/hdf5_low_h5l.cpp
//
// Low-level HDF5 `H5L` Link operations (14/14).

#include "hdf5_low_helpers.hpp"
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <keel/array.h>

namespace numkit::hdf5::low {

namespace {

bool containsLinkAddr(keel::ArrayRef<const keel::hdf5::Addr> list, keel::hdf5::Addr a) noexcept
{
    for (keel::usize i = 0; i < list.size(); ++i) {
        if (list[i] == a) return true;
    }
    return false;
}

void h5l_exists(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5L.exists");
    auto *mr = ctx.engine->allocator();
    const keel::String nm = requireScalarText(args[1], "H5L.exists", "name");
    auto tgt = resolveGroupAndRelPath(args[0], nm.as_ref(), "H5L.exists", /*followLeafMount=*/false, mr);
    outs[0] = Value::scalar(tgt.baseGroup.exists(tgt.relPath.as_ref()) ? 1.0 : 0.0, mr);
}

void h5l_create_hard(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 4u, 6u, "H5L.create_hard");
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5L.create_hard");
    const keel::String srcName = requireScalarText(args[1], "H5L.create_hard", "cur_name");

    keel::hdf5::Group dstGrp;
    if (tryGetH5Id(args[2]) == nullptr && resolveConstOrInt(args[2], "H5L.create_hard") == 0) {
        dstGrp = srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value();
    } else {
        dstGrp = resolveGroupLocation(args[2], "H5L.create_hard").second;
    }
    const keel::String dstName = requireScalarText(args[3], "H5L.create_hard", "new_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 5u) {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5L.create_hard")) lcpl = lp->lcpl;
    }
    auto err = dstGrp.create_hard_link(dstName.as_ref(), srcGrp, srcName.as_ref(), lcpl);
    if (err.is_err()) throwFromKeelError("H5L.create_hard", err);
}

void h5l_create_soft(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 5u, "H5L.create_soft");
    const keel::String targetPath = requireScalarText(args[0], "H5L.create_soft", "target_path");
    auto [fbox, dstGrp] = resolveGroupLocation(args[1], "H5L.create_soft");
    keel::unused(fbox);
    const keel::String linkName = requireScalarText(args[2], "H5L.create_soft", "link_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 4u) {
        if (const auto *lp = resolveOptionalPlist(args[3], PListKind::LinkCreate, "H5L.create_soft")) lcpl = lp->lcpl;
    }
    auto err = dstGrp.create_soft_link(linkName.as_ref(), targetPath.as_ref(), lcpl);
    if (err.is_err()) throwFromKeelError("H5L.create_soft", err);
}

void h5l_create_external(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 4u, 6u, "H5L.create_external");
    const keel::String extFile = requireScalarText(args[0], "H5L.create_external", "file_name");
    const keel::String extObj = requireScalarText(args[1], "H5L.create_external", "obj_name");
    auto [fbox, dstGrp] = resolveGroupLocation(args[2], "H5L.create_external");
    keel::unused(fbox);
    const keel::String linkName = requireScalarText(args[3], "H5L.create_external", "link_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 5u) {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5L.create_external")) lcpl = lp->lcpl;
    }
    auto err = dstGrp.create_external_link(linkName.as_ref(), extFile.as_ref(), extObj.as_ref(), lcpl);
    if (err.is_err()) throwFromKeelError("H5L.create_external", err);
}

void h5l_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 6u, "H5L.copy");
    auto *mr = ctx.engine->allocator();
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5L.copy");
    const keel::String srcName = requireScalarText(args[1], "H5L.copy", "src_name");

    keel::Arc<SharedFileBox> dstBox;
    keel::hdf5::Group dstGrp;
    if (tryGetH5Id(args[2]) == nullptr && resolveConstOrInt(args[2], "H5L.copy") == 0) {
        dstBox = srcBox;
        dstGrp = srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value();
    } else {
        auto [b, g] = resolveGroupLocation(args[2], "H5L.copy");
        dstBox = keel::move(b);
        dstGrp = keel::move(g);
    }
    const keel::String dstName = requireScalarText(args[3], "H5L.copy", "dest_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 5u) {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5L.copy")) lcpl = lp->lcpl;
    }

    auto li = srcGrp.link_info(srcName.as_ref(), mr);
    if (!li.is_ok()) throwFromKeelError("H5L.copy", li.error(), srcName.as_ref());

    if (li->type == keel::hdf5::LinkType::Soft) {
        auto err = dstGrp.create_soft_link(dstName.as_ref(), li->soft_target.as_ref(), lcpl);
        if (err.is_err()) throwFromKeelError("H5L.copy", err);
    } else if (li->type == keel::hdf5::LinkType::External) {
        auto err = dstGrp.create_external_link(dstName.as_ref(), li->ext_file.as_ref(), li->ext_object_path.as_ref(), lcpl);
        if (err.is_err()) throwFromKeelError("H5L.copy", err);
    } else {
        if (srcBox.get() == dstBox.get()) {
            auto err = dstGrp.create_hard_link(dstName.as_ref(), srcGrp, srcName.as_ref(), lcpl);
            if (err.is_err()) throwFromKeelError("H5L.copy", err);
        } else {
            keel::Array<CopiedAddrEntry> copied(mr);
            copyObjectAtAddr(srcBox->file, li->target_addr, dstBox->file, dstGrp, dstName.as_ref(), lcpl, 0u, copied,
                             mr, "H5L.copy");
        }
    }
}

void h5l_move(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 4u, 6u, "H5L.move");
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5L.move");
    const keel::String srcName = requireScalarText(args[1], "H5L.move", "src_name");
    keel::hdf5::Group dstGrp = (tryGetH5Id(args[2]) == nullptr && resolveConstOrInt(args[2], "H5L.move") == 0)
                                   ? srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value()
                                   : resolveGroupLocation(args[2], "H5L.move").second;
    const keel::String dstName = requireScalarText(args[3], "H5L.move", "dest_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 5u) {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5L.move")) lcpl = lp->lcpl;
    }
    auto err = srcGrp.move_link(srcName.as_ref(), dstGrp, dstName.as_ref(), lcpl);
    if (err.is_err()) throwFromKeelError("H5L.move", err);
}

void h5l_delete(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5L.delete");
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5L.delete");
    keel::unused(fbox);
    const keel::String nm = requireScalarText(args[1], "H5L.delete", "name");
    auto err = grp.delete_link(nm.as_ref());
    if (err.is_err()) throwFromKeelError("H5L.delete", err);
}

void h5l_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5L.get_info");
    auto *mr = ctx.engine->allocator();
    const keel::String nm = requireScalarText(args[1], "H5L.get_info", "name");
    auto tgt = resolveGroupAndRelPath(args[0], nm.as_ref(), "H5L.get_info", /*followLeafMount=*/false, mr);
    auto li = tgt.baseGroup.link_info(tgt.relPath.as_ref(), mr);
    if (!li.is_ok()) throwFromKeelError("H5L.get_info", li.error());

    Value st = numkit::structs::create(mr);
    numkit::structs::setField(st, 0, "type", Value::scalar(keel::as<keel::f64>(keel::to_underlying(li->type)), mr));
    numkit::structs::setField(st, 0, "corder_valid", Value::logicalScalar(li->creation_order_valid, mr));
    numkit::structs::setField(st, 0, "corder", Value::scalar(keel::as<keel::f64>(li->creation_order), mr));
    numkit::structs::setField(st, 0, "cset", Value::scalar((li->name_encoding == keel::hdf5::CharEncoding::Utf8) ? 1.0 : 0.0, mr));
    numkit::structs::setField(st, 0, "address",
                (li->type == keel::hdf5::LinkType::Hard) ? Value::scalar(keel::as<keel::f64>(li->target_addr), mr)
                                                         : Value::Empty);
    outs[0] = keel::move(st);
}

void h5l_get_val(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 2u, "H5L.get_val");
    checkH5Nargin(args.size(), 2u, 3u, "H5L.get_val");
    auto *mr = ctx.engine->allocator();
    const keel::String nm = requireScalarText(args[1], "H5L.get_val", "name");
    auto tgt = resolveGroupAndRelPath(args[0], nm.as_ref(), "H5L.get_val", /*followLeafMount=*/false, mr);
    auto li = tgt.baseGroup.link_info(tgt.relPath.as_ref(), mr);
    if (!li.is_ok()) throwFromKeelError("H5L.get_val", li.error());

    if (li->type == keel::hdf5::LinkType::Soft) {
        Value c = numkit::cells::create(1u, 1u, mr);
        numkit::cells::atMut(c, 0) = Value::fromString(li->soft_target.as_ref(), mr);
        outs[0] = keel::move(c);
    } else if (li->type == keel::hdf5::LinkType::External) {
        Value c = numkit::cells::create(1u, 2u, mr);
        numkit::cells::atMut(c, 0) = Value::fromString(li->ext_file.as_ref(), mr);
        numkit::cells::atMut(c, 1) = Value::fromString(li->ext_object_path.as_ref(), mr);
        outs[0] = keel::move(c);
    } else {
        throwH5Error("H5L.get_val", "link is neither soft nor external");
    }
}

void h5l_get_name_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 5u, "H5L.get_name_by_idx");
    checkH5Nargin(args.size(), 5u, 6u, "H5L.get_name_by_idx");
    auto *mr = ctx.engine->allocator();
    const keel::String grpName = requireScalarText(args[1], "H5L.get_name_by_idx", "group_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5L.get_name_by_idx"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5L.get_name_by_idx"));
    const keel::usize n = keel::as<keel::usize>(args[4].toScalar());
    auto tgt = resolveGroupAndRelPath(args[0], grpName.as_ref(), "H5L.get_name_by_idx", /*followLeafMount=*/true, mr);

    keel::hdf5::Group sub(keel::move(tgt.baseGroup));
    if (!tgt.relPath.empty() && tgt.relPath != "." && tgt.relPath != "/") {
        auto gRes = sub.open_group(tgt.relPath.as_ref());
        if (!gRes.is_ok()) throwFromKeelError("H5L.get_name_by_idx", gRes.error(), grpName.as_ref());
        sub = keel::move(*gRes);
    } else if (tgt.relPath == "/") {
        sub = tgt.fileBox->file.root();
    }
    auto links = sub.list_links(idxField, order, mr);
    if (!links.is_ok() || n >= links->size()) throwH5Error("H5L.get_name_by_idx", "link index out of range");
    outs[0] = Value::fromString((*links)[n].name.as_ref(), mr);
}

void runLinkIterate(keel::Arc<SharedFileBox> fbox, keel::hdf5::Group grp, keel::hdf5::IndexField idxField,
                    keel::hdf5::IterOrder order, keel::usize startIdx, const Value &cbHandle, Value opData,
                    keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    auto links = grp.list_links(idxField, order, mr);
    if (!links.is_ok()) throwFromKeelError(fnName, links.error());

    auto gWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
    gWrap->kind = H5IdKind::Group;
    gWrap->fileBox = keel::move(fbox);
    gWrap->group = keel::move(grp);
    Value grpIdVal = wrapH5Payload(keel::move(gWrap), mr);

    keel::f64 status = 0.0;
    keel::usize idxOut = startIdx;
    for (keel::usize i = startIdx; i < links->size(); ++i) {
        idxOut = i + 1u;
        Value cbArgs[3] = {grpIdVal, Value::fromString((*links)[i].name.as_ref(), mr), opData};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 3u), 2u, ctx.env);
        if (!cbOuts.empty()) status = cbOuts[0].toScalar();
        if (cbOuts.size() >= 2u) opData = cbOuts[1];
        if (status < 0.0) throwH5Error(fnName, "callback returned negative status");
        if (status > 0.0) break;
    }
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxOut), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = keel::move(opData);
}

void h5l_iterate(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 6u, "H5L.iterate");
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5L.iterate");
    const auto idxField = toIndexField(resolveConstOrInt(args[1], "H5L.iterate"));
    const auto order = toIterOrder(resolveConstOrInt(args[2], "H5L.iterate"));
    const keel::usize startIdx = (args.size() >= 5u && !args[3].isEmpty()) ? keel::as<keel::usize>(args[3].toScalar()) : 0u;
    const Value &cbHandle = (args.size() >= 5u) ? args[4] : args[3];
    Value opData = (args.size() >= 6u) ? args[5] : Value::Empty;

    runLinkIterate(keel::move(fbox), keel::move(grp), idxField, order, startIdx, cbHandle, keel::move(opData), nargout,
                   outs, ctx, "H5L.iterate");
}

void h5l_iterate_by_name(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                         CallContext &ctx)
{
    checkH5Nargin(args.size(), 6u, 8u, "H5L.iterate_by_name");
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5L.iterate_by_name");
    const keel::String grpName = requireScalarText(args[1], "H5L.iterate_by_name", "group_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5L.iterate_by_name"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5L.iterate_by_name"));
    const keel::usize startIdx = args[4].isEmpty() ? 0u : keel::as<keel::usize>(args[4].toScalar());
    const Value &cbHandle = args[5];
    Value opData = (args.size() >= 7u) ? args[6] : Value::Empty;

    keel::hdf5::Group sub(keel::move(baseGrp));
    if (!grpName.empty() && grpName != ".") {
        auto gRes = sub.open_group(grpName.as_ref());
        if (!gRes.is_ok()) throwFromKeelError("H5L.iterate_by_name", gRes.error(), grpName.as_ref());
        sub = keel::move(*gRes);
    }
    runLinkIterate(keel::move(fbox), keel::move(sub), idxField, order, startIdx, cbHandle, keel::move(opData), nargout,
                   outs, ctx, "H5L.iterate_by_name");
}

keel::f64 visitLinksDfs(keel::hdf5::File &file, const keel::hdf5::Group &curGrp, keel::StringRef prefix,
                        keel::hdf5::IndexField idxField, keel::hdf5::IterOrder order, const Value &rootGrpIdVal,
                        const Value &cbHandle, Value &opData, keel::Array<keel::hdf5::Addr> &visitedGroups,
                        CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    visitedGroups.push_back(curGrp.addr());

    auto links = curGrp.list_links(idxField, order, mr);
    if (!links.is_ok()) return 0.0;

    for (keel::usize i = 0; i < links->size(); ++i) {
        const auto &li = (*links)[i];
        keel::String relPath(mr);
        if (!prefix.empty()) {
            relPath.append(prefix);
            relPath.push_back('/');
        }
        relPath.append(li.name.as_ref());

        Value cbArgs[3] = {rootGrpIdVal, Value::fromString(relPath.as_ref(), mr), opData};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 3u), 2u, ctx.env);
        keel::f64 status = (!cbOuts.empty()) ? cbOuts[0].toScalar() : 0.0;
        if (cbOuts.size() >= 2u) opData = cbOuts[1];
        if (status < 0.0) throwH5Error(fnName, "callback returned negative status");
        if (status > 0.0) return status;

        if (li.type == keel::hdf5::LinkType::Hard && !containsLinkAddr(visitedGroups.as_ref(), li.target_addr)) {
            if (auto oi = file.deref_info(keel::hdf5::ObjectRef{li.target_addr});
                oi.is_ok() && oi->type == keel::hdf5::ObjectType::Group) {
                if (auto subGrp = file.deref_group(keel::hdf5::ObjectRef{li.target_addr}); subGrp.is_ok()) {
                    status = visitLinksDfs(file, *subGrp, relPath.as_ref(), idxField, order, rootGrpIdVal, cbHandle,
                                           opData, visitedGroups, ctx, fnName);
                    if (status != 0.0) return status;
                }
            }
        }
    }
    return 0.0;
}

void h5l_visit(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 5u, "H5L.visit");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5L.visit");
    const auto idxField = toIndexField(resolveConstOrInt(args[1], "H5L.visit"));
    const auto order = toIterOrder(resolveConstOrInt(args[2], "H5L.visit"));
    const Value &cbHandle = args[3];
    Value opData = (args.size() >= 5u) ? args[4] : Value::Empty;

    auto gWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
    gWrap->kind = H5IdKind::Group;
    gWrap->fileBox = fbox;
    gWrap->group = fbox->file.deref_group(keel::hdf5::ObjectRef{grp.addr()}).value();
    Value rootIdVal = wrapH5Payload(keel::move(gWrap), mr);

    keel::Array<keel::hdf5::Addr> visited(mr);
    const keel::f64 status =
        visitLinksDfs(fbox->file, grp, "", idxField, order, rootIdVal, cbHandle, opData, visited, ctx, "H5L.visit");
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = keel::move(opData);
}

void h5l_visit_by_name(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 5u, 7u, "H5L.visit_by_name");
    auto *mr = ctx.engine->allocator();
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5L.visit_by_name");
    const keel::String grpName = requireScalarText(args[1], "H5L.visit_by_name", "group_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5L.visit_by_name"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5L.visit_by_name"));
    const Value &cbHandle = args[4];
    Value opData = (args.size() >= 6u) ? args[5] : Value::Empty;

    keel::hdf5::Group targetGrp(keel::move(baseGrp));
    if (!grpName.empty() && grpName != ".") {
        auto gRes = targetGrp.open_group(grpName.as_ref());
        if (!gRes.is_ok()) throwFromKeelError("H5L.visit_by_name", gRes.error(), grpName.as_ref());
        targetGrp = keel::move(*gRes);
    }

    auto gWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
    gWrap->kind = H5IdKind::Group;
    gWrap->fileBox = fbox;
    gWrap->group = fbox->file.deref_group(keel::hdf5::ObjectRef{targetGrp.addr()}).value();
    Value rootIdVal = wrapH5Payload(keel::move(gWrap), mr);

    keel::Array<keel::hdf5::Addr> visited(mr);
    const keel::f64 status = visitLinksDfs(fbox->file, targetGrp, "", idxField, order, rootIdVal, cbHandle, opData,
                                           visited, ctx, "H5L.visit_by_name");
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = keel::move(opData);
}

constexpr BuiltinEntry kH5lEntries[] = {
    {"H5L.exists",          &h5l_exists},
    {"H5L.create_hard",     &h5l_create_hard},
    {"H5L.create_soft",     &h5l_create_soft},
    {"H5L.create_external", &h5l_create_external},
    {"H5L.copy",            &h5l_copy},
    {"H5L.move",            &h5l_move},
    {"H5L.delete",          &h5l_delete},
    {"H5L.get_info",        &h5l_get_info},
    {"H5L.get_val",         &h5l_get_val},
    {"H5L.get_name_by_idx", &h5l_get_name_by_idx},
    {"H5L.iterate",         &h5l_iterate},
    {"H5L.iterate_by_name", &h5l_iterate_by_name},
    {"H5L.visit",           &h5l_visit},
    {"H5L.visit_by_name",   &h5l_visit_by_name},
};

} // namespace

void registerHdf5LowH5l(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5lEntries, sizeof(kH5lEntries) / sizeof(kH5lEntries[0])));
}

} // namespace numkit::hdf5::low
