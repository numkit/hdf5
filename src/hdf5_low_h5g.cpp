// src/hdf5_low_h5g.cpp
//
// Low-level HDF5 `H5G` group operations and mount/location resolution helpers.

#include "hdf5_low_helpers.hpp"
#include <numkit/value/struct_ops.hpp>

namespace numkit::hdf5::low {

keel::String joinH5ObjectPath(keel::StringRef basePath, keel::StringRef relPath, keel::Allocator *alloc)
{
    if (!relPath.empty() && relPath[0] == '/') {
        return keel::String::from(relPath, alloc);
    }
    if (relPath.empty() || relPath == ".") {
        return basePath.empty() ? keel::String::from("/", alloc) : keel::String::from(basePath, alloc);
    }
    keel::String out(alloc);
    if (basePath.empty() || basePath == "/") {
        out.push_back('/');
        out.append(relPath);
    } else {
        out.append(basePath);
        out.push_back('/');
        out.append(relPath);
    }
    return out;
}

void followActiveMountOnGroup(keel::Arc<SharedFileBox> &fbox, keel::hdf5::Group &grp)
{
    for (keel::usize depth = 0u; depth < 16u && fbox; ++depth) {
        bool redirected = false;
        for (keel::usize i = 0u; i < fbox->mounts.size(); ++i) {
            const auto &m = fbox->mounts[i];
            if (m.parentGroupAddr == grp.addr() && m.childFile && m.childFile->file.is_open()) {
                fbox = m.childFile;
                grp = fbox->file.root();
                redirected = true;
                break;
            }
        }
        if (!redirected) break;
    }
}

keel::Pair<keel::Arc<SharedFileBox>, keel::hdf5::Group>
resolveGroupLocation(const Value &locVal, keel::StringRef fnName, keel::String *outBasePath, bool followMount)
{
    H5IdPayload &loc = requireValidH5Id(locVal, fnName);
    if (!loc.fileBox || !loc.fileBox->file.is_open()) {
        throwH5Error(fnName, "underlying HDF5 file is closed", "closedFile");
    }
    if (loc.kind == H5IdKind::File) {
        if (outBasePath) *outBasePath = keel::String::from("/");
        keel::Arc<SharedFileBox> fb = loc.fileBox;
        keel::hdf5::Group rg = fb->file.root();
        if (followMount) followActiveMountOnGroup(fb, rg);
        return keel::make_pair(keel::move(fb), keel::move(rg));
    }
    if (loc.kind == H5IdKind::Group) {
        if (outBasePath) *outBasePath = loc.objPath.clone();
        auto g = loc.fileBox->file.deref_group(keel::hdf5::ObjectRef{loc.group.addr()});
        if (!g.is_ok()) throwFromKeelError(fnName, g.error());
        keel::Arc<SharedFileBox> fb = loc.fileBox;
        keel::hdf5::Group grp = keel::move(g.value());
        if (followMount) followActiveMountOnGroup(fb, grp);
        return keel::make_pair(keel::move(fb), keel::move(grp));
    }
    throwH5Error(fnName, "location identifier must be an H5F file or H5G group", "badLocationId");
}

ResolvedMountTarget resolveGroupAndRelPath(const Value &locVal, keel::StringRef rawPath, keel::StringRef fnName,
                                           bool followLeafMount, keel::Allocator *alloc)
{
    keel::String basePath(alloc);
    auto [fbox, curGrp] = resolveGroupLocation(locVal, fnName, &basePath, /*followMount=*/true);
    ResolvedMountTarget out(alloc);
    out.fullLogicalPath = joinH5ObjectPath(basePath.as_ref(), rawPath, alloc);

    if (!rawPath.empty() && rawPath[0] == '/') {
        H5IdPayload &origLoc = requireValidH5Id(locVal, fnName);
        fbox = origLoc.fileBox;
        curGrp = fbox->file.root();
        followActiveMountOnGroup(fbox, curGrp);
    }

    if (fbox->mounts.empty()) {
        out.fileBox = keel::move(fbox);
        out.baseGroup = keel::move(curGrp);
        out.relPath = keel::String::from(rawPath, alloc);
        return out;
    }

    keel::StringRef rem = rawPath;
    while (!rem.empty() && rem[0] == '/') rem = rem.substr(1u);
    while (rem.size() > 1u && rem[rem.size() - 1u] == '/') rem = rem.substr(0u, rem.size() - 1u);

    if (rem.empty() || rem == ".") {
        if (followLeafMount) followActiveMountOnGroup(fbox, curGrp);
        out.fileBox = keel::move(fbox);
        out.baseGroup = keel::move(curGrp);
        out.relPath = keel::String::from(".", alloc);
        return out;
    }

    while (!rem.empty() && !fbox->mounts.empty()) {
        keel::usize slash = 0u;
        while (slash < rem.size() && rem[slash] != '/') ++slash;
        const keel::StringRef seg = rem.substr(0u, slash);
        keel::StringRef rest = (slash < rem.size()) ? rem.substr(slash + 1u) : keel::StringRef{};
        while (!rest.empty() && rest[0] == '/') rest = rest.substr(1u);

        if (seg.empty() || seg == ".") {
            rem = rest;
            continue;
        }
        if (rest.empty() && !followLeafMount) {
            break;
        }

        auto subGrp = curGrp.open_group(seg);
        if (!subGrp.is_ok()) {
            break;
        }
        bool crossedMount = false;
        for (keel::usize i = 0u; i < fbox->mounts.size(); ++i) {
            const auto &m = fbox->mounts[i];
            if (m.parentGroupAddr == subGrp->addr() && m.childFile && m.childFile->file.is_open()) {
                fbox = m.childFile;
                curGrp = fbox->file.root();
                followActiveMountOnGroup(fbox, curGrp);
                crossedMount = true;
                break;
            }
        }
        if (rest.empty()) {
            if (crossedMount) {
                rem = ".";
            }
            break;
        }
        if (!crossedMount) {
            curGrp = keel::move(subGrp.value());
        }
        rem = rest;
    }

    out.fileBox = keel::move(fbox);
    out.baseGroup = keel::move(curGrp);
    out.relPath = keel::String::from(rem.empty() ? keel::StringRef(".") : rem, alloc);
    return out;
}

namespace {

void h5g_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 2u && args.size() != 3u && args.size() != 5u) {
        throwH5Error("H5G.create", "expected 2, 3, or 5 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5G.create", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5G.create", /*followLeafMount=*/false, mr);

    keel::hdf5::LinkCreateProps lcpl{};
    keel::hdf5::GroupCreateProps gcpl{};
    if (args.size() == 5u) {
        if (const auto *lp = resolveOptionalPlist(args[2], PListKind::LinkCreate, "H5G.create")) lcpl = lp->lcpl;
        if (const auto *gp = resolveOptionalPlist(args[3], PListKind::GroupCreate, "H5G.create")) gcpl = gp->gcpl;
    }

    auto gRes = tgt.baseGroup.create_group(tgt.relPath.as_ref(), lcpl, gcpl);
    if (!gRes.is_ok()) throwFromKeelError("H5G.create", gRes.error(), name.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Group;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->group = keel::move(gRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5g_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5G.open");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5G.open", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5G.open", /*followLeafMount=*/true, mr);

    auto gRes = (tgt.relPath.as_ref() == ".")
                    ? tgt.fileBox->file.deref_group(keel::hdf5::ObjectRef{tgt.baseGroup.addr()})
                    : tgt.baseGroup.open_group(tgt.relPath.as_ref());
    if (!gRes.is_ok()) throwFromKeelError("H5G.open", gRes.error(), name.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Group;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->group = keel::move(gRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5g_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5G.close");
    requireValidH5Id(args[0], "H5G.close", H5IdKind::Group).closeNow();
}

void h5g_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5G.flush");
    H5IdPayload &g = requireValidH5Id(args[0], "H5G.flush", H5IdKind::Group);
    if (g.fileBox && g.fileBox->file.is_open()) {
        auto err = g.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5G.flush", err);
    }
}

void h5g_refresh(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5G.refresh");
    keel::discard(requireValidH5Id(args[0], "H5G.refresh", H5IdKind::Group));
}

void h5g_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5G.get_info");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_info", nullptr, /*followMount=*/false);
    auto giRes = grp.info();
    if (!giRes.is_ok()) throwFromKeelError("H5G.get_info", giRes.error());

    bool isMounted = false;
    for (keel::usize i = 0; i < fbox->mounts.size(); ++i) {
        if (fbox->mounts[i].parentGroupAddr == grp.addr()) isMounted = true;
    }

    Value st = numkit::structs::create(mr);
    numkit::structs::setField(st, 0, "storage_type", Value::scalar(giRes->dense_storage ? 2.0 : 1.0, mr));
    numkit::structs::setField(st, 0, "nlinks", Value::scalar(keel::as<keel::f64>(giRes->num_links), mr));
    numkit::structs::setField(st, 0, "max_corder", Value::scalar(keel::as<keel::f64>(giRes->max_creation_order), mr));
    numkit::structs::setField(st, 0, "mounted", Value::scalar(isMounted ? 1.0 : 0.0, mr));
    outs[0] = keel::move(st);
}

void h5g_get_create_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5G.get_create_plist");
    auto *mr = ctx.engine->allocator();
    keel::discard(requireValidH5Id(args[0], "H5G.get_create_plist", H5IdKind::Group));
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::GroupCreate;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5g_set_comment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5G.set_comment");
    H5IdPayload &loc = requireValidH5Id(args[0], "H5G.set_comment");
    const keel::String name = requireScalarText(args[1], "H5G.set_comment", "name");
    const keel::String comment = requireScalarText(args[2], "H5G.set_comment", "comment");
    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (name.empty() || name == ".") {
        addr = extractPayloadObjectAddr(loc, "H5G.set_comment");
    } else {
        auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.set_comment");
        keel::unused(fbox);
        auto oi = grp.child_object_info(name.as_ref());
        if (!oi.is_ok()) throwFromKeelError("H5G.set_comment", oi.error(), name.as_ref());
        addr = oi->addr;
    }
    auto err = loc.fileBox->file.set_object_comment(addr, comment.as_ref());
    if (err.is_err()) throwFromKeelError("H5G.set_comment", err);
}

void h5g_get_comment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5G.get_comment");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5G.get_comment");
    const keel::String name = requireScalarText(args[1], "H5G.get_comment", "name");
    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (name.empty() || name == ".") {
        addr = extractPayloadObjectAddr(loc, "H5G.get_comment");
    } else {
        auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_comment");
        keel::unused(fbox);
        auto oi = grp.child_object_info(name.as_ref());
        if (!oi.is_ok()) throwFromKeelError("H5G.get_comment", oi.error(), name.as_ref());
        addr = oi->addr;
    }
    auto cRes = loc.fileBox->file.get_object_comment(addr, mr);
    if (!cRes.is_ok()) throwFromKeelError("H5G.get_comment", cRes.error());
    outs[0] = Value::fromString(cRes->as_ref(), mr);
}

void h5g_get_linkval(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5G.get_linkval");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_linkval");
    keel::unused(fbox);
    const keel::String name = requireScalarText(args[1], "H5G.get_linkval", "name");
    auto li = grp.link_info(name.as_ref(), mr);
    if (!li.is_ok()) throwFromKeelError("H5G.get_linkval", li.error(), name.as_ref());
    if (li->type != keel::hdf5::LinkType::Soft) {
        throwH5Error("H5G.get_linkval", "specified link is not a symbolic soft link");
    }
    outs[0] = Value::fromString(li->soft_target.as_ref(), mr);
}

void h5g_get_num_objs(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5G.get_num_objs");
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_num_objs");
    keel::unused(fbox);
    auto gi = grp.info();
    if (!gi.is_ok()) throwFromKeelError("H5G.get_num_objs", gi.error());
    outs[0] = Value::scalar(keel::as<keel::f64>(gi->num_links), ctx.engine->allocator());
}

void h5g_get_objname_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5G.get_objname_by_idx");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_objname_by_idx");
    keel::unused(fbox);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    auto links = grp.list_links(keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr);
    if (!links.is_ok() || idx >= links->size()) throwH5Error("H5G.get_objname_by_idx", "index out of range");
    outs[0] = Value::fromString((*links)[idx].name.as_ref(), mr);
}

void h5g_get_objtype_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5G.get_objtype_by_idx");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_objtype_by_idx");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    auto links = grp.list_links(keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr);
    if (!links.is_ok() || idx >= links->size()) throwH5Error("H5G.get_objtype_by_idx", "index out of range");

    const auto &li = (*links)[idx];
    if (li.type == keel::hdf5::LinkType::Soft) {
        outs[0] = Value::scalar(3.0, mr);
        return;
    }
    auto oi = fbox->file.deref_info(keel::hdf5::ObjectRef{li.target_addr});
    keel::f64 code = -1.0;
    if (oi.is_ok()) {
        if (oi->type == keel::hdf5::ObjectType::Group) code = 0.0;
        else if (oi->type == keel::hdf5::ObjectType::Dataset) code = 1.0;
        else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) code = 2.0;
    }
    outs[0] = Value::scalar(code, mr);
}

void h5g_get_objinfo(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5G.get_objinfo");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_objinfo");
    keel::unused(fbox);
    const keel::String name = requireScalarText(args[1], "H5G.get_objinfo", "name");
    const bool follow = args[2].isLogical() ? args[2].toBool() : (args[2].toScalar() != 0.0);

    Value st = numkit::structs::create(mr);
    if (!follow && name != "." && !name.empty()) {
        if (auto li = grp.link_info(name.as_ref(), mr); li.is_ok() && li->type == keel::hdf5::LinkType::Soft) {
            numkit::structs::setField(st, 0, "fileno", Value::matrix(1u, 2u, ValueType::DOUBLE, mr));
            numkit::structs::setField(st, 0, "objno", Value::matrix(1u, 2u, ValueType::DOUBLE, mr));
            numkit::structs::setField(st, 0, "nlink", Value::scalar(1.0, mr));
            numkit::structs::setField(st, 0, "type", Value::scalar(3.0, mr));
            numkit::structs::setField(st, 0, "mtime", Value::scalar(0.0, mr));
            numkit::structs::setField(st, 0, "linklen", Value::scalar(keel::as<keel::f64>(li->soft_target.size() + 1u), mr));
            outs[0] = keel::move(st);
            return;
        }
    }

    auto oi = (name.empty() || name == ".") ? grp.object_info() : grp.child_object_info(name.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5G.get_objinfo", oi.error(), name.as_ref());

    keel::f64 h5gType = -1.0;
    if (oi->type == keel::hdf5::ObjectType::Group) h5gType = 0.0;
    else if (oi->type == keel::hdf5::ObjectType::Dataset) h5gType = 1.0;
    else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) h5gType = 2.0;

    Value objno = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    objno.dataMut<keel::f64>()[0] = keel::as<keel::f64>(oi->addr & 0xFFFFFFFFULL);
    objno.dataMut<keel::f64>()[1] = keel::as<keel::f64>(oi->addr >> 32u);

    numkit::structs::setField(st, 0, "fileno", Value::matrix(1u, 2u, ValueType::DOUBLE, mr));
    numkit::structs::setField(st, 0, "objno", keel::move(objno));
    numkit::structs::setField(st, 0, "nlink", Value::scalar(keel::as<keel::f64>(oi->ref_count), mr));
    numkit::structs::setField(st, 0, "type", Value::scalar(h5gType, mr));
    numkit::structs::setField(st, 0, "mtime", Value::scalar(keel::as<keel::f64>(oi->mtime), mr));
    numkit::structs::setField(st, 0, "linklen", Value::scalar(0.0, mr));
    outs[0] = keel::move(st);
}

void h5g_iterate(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 4u, "H5G.iterate");
    auto *mr = ctx.engine->allocator();
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5G.iterate");
    const keel::String grpName = requireScalarText(args[1], "H5G.iterate", "name");
    const keel::usize startIdx = args[2].isEmpty() ? 0u : keel::as<keel::usize>(args[2].toScalar());
    const Value &cbHandle = args[3];

    keel::hdf5::Group targetGrp = (grpName.empty() || grpName == ".") ? keel::move(baseGrp)
                                                                      : baseGrp.open_group(grpName.as_ref()).value();
    auto links = targetGrp.list_links(keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr);
    if (!links.is_ok()) throwFromKeelError("H5G.iterate", links.error());

    auto gWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
    gWrap->kind = H5IdKind::Group;
    gWrap->fileBox = keel::move(fbox);
    gWrap->group = keel::move(targetGrp);
    Value grpIdVal = wrapH5Payload(keel::move(gWrap), mr);

    keel::f64 status = 0.0;
    keel::usize idxOut = startIdx;
    for (keel::usize i = startIdx; i < links->size(); ++i) {
        idxOut = i + 1u;
        Value cbArgs[2] = {grpIdVal, Value::fromString((*links)[i].name.as_ref(), mr)};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 2u), 1u, ctx.env);
        if (!cbOuts.empty()) status = cbOuts[0].toScalar();
        if (status < 0.0) throwH5Error("H5G.iterate", "callback returned negative status");
        if (status > 0.0) break;
    }
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxOut), mr);
}

void h5g_link2(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 5u, 5u, "H5G.link2");
    const keel::i64 ltype = resolveConstOrInt(args[2], "H5G.link2");
    const keel::String curName = requireScalarText(args[1], "H5G.link2", "current_name");
    const keel::String newName = requireScalarText(args[4], "H5G.link2", "new_name");

    if (ltype == 1) {
        keel::hdf5::Group dstGrp = (tryGetH5Id(args[3]) == nullptr && resolveConstOrInt(args[3], "H5G.link2") == 0)
                                       ? resolveGroupLocation(args[0], "H5G.link2").second
                                       : resolveGroupLocation(args[3], "H5G.link2").second;
        auto err = dstGrp.create_soft_link(newName.as_ref(), curName.as_ref());
        if (err.is_err()) throwFromKeelError("H5G.link2", err);
    } else {
        auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5G.link2");
        keel::hdf5::Group dstGrp = (tryGetH5Id(args[3]) == nullptr && resolveConstOrInt(args[3], "H5G.link2") == 0)
                                       ? srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value()
                                       : resolveGroupLocation(args[3], "H5G.link2").second;
        auto err = dstGrp.create_hard_link(newName.as_ref(), srcGrp, curName.as_ref());
        if (err.is_err()) throwFromKeelError("H5G.link2", err);
    }
}

void h5g_move2(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 4u, 4u, "H5G.move2");
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5G.move2");
    const keel::String srcName = requireScalarText(args[1], "H5G.move2", "src_name");
    keel::hdf5::Group dstGrp = (tryGetH5Id(args[2]) == nullptr && resolveConstOrInt(args[2], "H5G.move2") == 0)
                                   ? srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value()
                                   : resolveGroupLocation(args[2], "H5G.move2").second;
    const keel::String dstName = requireScalarText(args[3], "H5G.move2", "dst_name");
    auto err = srcGrp.move_link(srcName.as_ref(), dstGrp, dstName.as_ref());
    if (err.is_err()) throwFromKeelError("H5G.move2", err);
}

void h5g_unlink(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5G.unlink");
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.unlink");
    keel::unused(fbox);
    const keel::String nm = requireScalarText(args[1], "H5G.unlink", "name");
    auto err = grp.delete_link(nm.as_ref());
    if (err.is_err()) throwFromKeelError("H5G.unlink", err);
}

constexpr BuiltinEntry kH5gEntries[] = {
    {"H5G.create",             &h5g_create},
    {"H5G.open",               &h5g_open},
    {"H5G.close",              &h5g_close},
    {"H5G.flush",              &h5g_flush},
    {"H5G.refresh",            &h5g_refresh},
    {"H5G.get_info",           &h5g_get_info},
    {"H5G.get_create_plist",   &h5g_get_create_plist},
    {"H5G.set_comment",        &h5g_set_comment},
    {"H5G.get_comment",        &h5g_get_comment},
    {"H5G.get_linkval",        &h5g_get_linkval},
    {"H5G.get_num_objs",       &h5g_get_num_objs},
    {"H5G.get_objname_by_idx", &h5g_get_objname_by_idx},
    {"H5G.get_objtype_by_idx", &h5g_get_objtype_by_idx},
    {"H5G.get_objinfo",        &h5g_get_objinfo},
    {"H5G.iterate",            &h5g_iterate},
    {"H5G.link2",              &h5g_link2},
    {"H5G.move2",              &h5g_move2},
    {"H5G.unlink",             &h5g_unlink},
};

} // namespace

void registerHdf5LowH5g(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5gEntries, sizeof(kH5gEntries) / sizeof(kH5gEntries[0])));
}

} // namespace numkit::hdf5::low
