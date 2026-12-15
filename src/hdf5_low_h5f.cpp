// src/hdf5_low_h5f.cpp
//
// Low-level HDF5 `H5F` file operations and default MDC config builder.

#include "hdf5_low_helpers.hpp"
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <keel/array.h>

namespace numkit::hdf5::low {

Value buildDefaultMdcConfigStruct(keel::Allocator *mr)
{
    Value st = numkit::structs::create(mr);
    numkit::structs::setField(st, 0, "version", Value::scalar(1.0, mr));
    numkit::structs::setField(st, 0, "rpt_fcn_enabled", Value::logicalScalar(false, mr));
    numkit::structs::setField(st, 0, "open_trace_file", Value::logicalScalar(false, mr));
    numkit::structs::setField(st, 0, "close_trace_file", Value::logicalScalar(false, mr));
    numkit::structs::setField(st, 0, "trace_file_name", Value::fromString("", mr));
    numkit::structs::setField(st, 0, "evictions_enabled", Value::logicalScalar(true, mr));
    numkit::structs::setField(st, 0, "set_initial_size", Value::logicalScalar(true, mr));
    numkit::structs::setField(st, 0, "initial_size", Value::scalar(2097152.0, mr));
    numkit::structs::setField(st, 0, "min_clean_fraction", Value::scalar(0.01, mr));
    numkit::structs::setField(st, 0, "max_size", Value::scalar(33554432.0, mr));
    numkit::structs::setField(st, 0, "min_size", Value::scalar(1048576.0, mr));
    numkit::structs::setField(st, 0, "epoch_length", Value::scalar(50000.0, mr));
    numkit::structs::setField(st, 0, "incr_mode", Value::scalar(1.0, mr));
    numkit::structs::setField(st, 0, "lower_hr_threshold", Value::scalar(0.9, mr));
    numkit::structs::setField(st, 0, "increment", Value::scalar(2.0, mr));
    numkit::structs::setField(st, 0, "apply_max_increment", Value::logicalScalar(true, mr));
    numkit::structs::setField(st, 0, "max_increment", Value::scalar(4194304.0, mr));
    numkit::structs::setField(st, 0, "flash_incr_mode", Value::scalar(1.0, mr));
    numkit::structs::setField(st, 0, "flash_multiple", Value::scalar(1.4, mr));
    numkit::structs::setField(st, 0, "flash_threshold", Value::scalar(0.25, mr));
    numkit::structs::setField(st, 0, "decr_mode", Value::scalar(2.0, mr));
    numkit::structs::setField(st, 0, "upper_hr_threshold", Value::scalar(0.999, mr));
    numkit::structs::setField(st, 0, "decrement", Value::scalar(0.9, mr));
    numkit::structs::setField(st, 0, "apply_max_decrement", Value::logicalScalar(true, mr));
    numkit::structs::setField(st, 0, "max_decrement", Value::scalar(1048576.0, mr));
    numkit::structs::setField(st, 0, "epochs_before_eviction", Value::scalar(3.0, mr));
    numkit::structs::setField(st, 0, "apply_empty_reserve", Value::logicalScalar(true, mr));
    numkit::structs::setField(st, 0, "empty_reserve", Value::scalar(0.1, mr));
    numkit::structs::setField(st, 0, "dirty_bytes_threshold", Value::scalar(262144.0, mr));
    numkit::structs::setField(st, 0, "metadata_write_strategy", Value::scalar(1.0, mr));
    return st;
}

namespace {

void h5f_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 4u, "H5F.create");
    auto *mr = ctx.engine->allocator();
    const keel::String path = requireScalarText(args[0], "H5F.create", "filename");

    keel::hdf5::CreateMode mode = keel::hdf5::CreateMode::Truncate;
    if (args.size() >= 2u) {
        const keel::i64 flags = resolveConstOrInt(args[1], "H5F.create");
        if (flags == 4) mode = keel::hdf5::CreateMode::Exclusive;
        else if (flags == 2) mode = keel::hdf5::CreateMode::Truncate;
        else throwH5Error("H5F.create", "invalid creation flags (expected H5F_ACC_TRUNC or H5F_ACC_EXCL)");
    }

    keel::hdf5::FileCreateProps fcpl{};
    keel::hdf5::FileAccessProps fapl{};
    if (args.size() >= 3u) {
        if (const auto *p = resolveOptionalPlist(args[2], PListKind::FileCreate, "H5F.create")) fcpl = p->fcpl;
    }
    if (args.size() >= 4u) {
        if (const auto *p = resolveOptionalPlist(args[3], PListKind::FileAccess, "H5F.create")) fapl = p->fapl;
    }

    auto box = keel::make_arc_in<SharedFileBox>(mr, mr);
    box->file = createNewHdf5(ctx.engine, path.as_ref(), mode, fcpl, fapl, "H5F.create", mr);
    box->path = path.clone(mr);
    box->writable = true;

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::File;
    hp->fileBox = keel::move(box);
    hp->objPath = keel::String::from("/", mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 3u, "H5F.open");
    auto *mr = ctx.engine->allocator();
    const keel::String path = requireScalarText(args[0], "H5F.open", "filename");

    bool rdwr = false;
    if (args.size() >= 2u) {
        const keel::i64 flags = resolveConstOrInt(args[1], "H5F.open");
        if ((flags & 1) != 0) rdwr = true;
        else if ((flags & ~64) == 0) rdwr = false;
        else throwH5Error("H5F.open", "invalid open flags (expected H5F_ACC_RDONLY or H5F_ACC_RDWR)");
    }

    keel::hdf5::FileAccessProps fapl{};
    if (args.size() >= 3u) {
        if (const auto *p = resolveOptionalPlist(args[2], PListKind::FileAccess, "H5F.open")) fapl = p->fapl;
    }

    auto box = keel::make_arc_in<SharedFileBox>(mr, mr);
    keel::String resolvedPath(mr);
    if (rdwr) {
        box->file = openHdf5ReadWrite(ctx.engine, path.as_ref(), "H5F.open", fapl, mr);
        box->path = path.clone(mr);
        box->writable = true;
    } else {
        box->file = openHdf5Read(ctx.engine, path.as_ref(), "H5F.open", &resolvedPath, fapl, mr);
        box->path = resolvedPath.empty() ? path.clone(mr) : keel::move(resolvedPath);
        box->writable = false;
    }

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::File;
    hp->fileBox = keel::move(box);
    hp->objPath = keel::String::from("/", mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_reopen(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.reopen");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &orig = requireValidH5Id(args[0], "H5F.reopen", H5IdKind::File);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::File;
    hp->fileBox = orig.fileBox;
    hp->objPath = keel::String::from("/", mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.close");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.close", H5IdKind::File);
    p.closeNow();
}

void h5f_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5F.flush");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.flush");
    keel::discard(resolveConstOrInt(args[1], "H5F.flush"));
    if (p.fileBox && p.fileBox->file.is_open()) {
        auto err = p.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5F.flush", err);
    }
}

void h5f_is_hdf5(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.is_hdf5");
    const keel::String path = requireScalarText(args[0], "H5F.is_hdf5", "filename");
    auto resolved = ctx.engine->resolvePath(path.as_ref());
    if (!resolved.fs || !resolved.fs->exists(resolved.path.as_ref())) {
        throwH5Error("H5F.is_hdf5", keel::format("file '{}' does not exist", path.as_ref()), "fileNotFound");
    }
    auto reader = resolved.fs->openRead(resolved.path.as_ref());
    const bool ok = reader && keel::hdf5::File::is_hdf5(*reader);
    outs[0] = Value::scalar(ok ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5f_get_filesize(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_filesize");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_filesize", H5IdKind::File);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.fileBox->file.info().file_byte_size), ctx.engine->allocator());
}

void h5f_get_freespace(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_freespace");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_freespace", H5IdKind::File);
    const auto fi = p.fileBox->file.info();
    const keel::u64 freeBytes = (fi.file_byte_size > fi.eoa) ? (fi.file_byte_size - fi.eoa) : 0u;
    outs[0] = Value::scalar(keel::as<keel::f64>(freeBytes), ctx.engine->allocator());
}

void h5f_get_intent(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_intent");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_intent", H5IdKind::File);
    keel::u32 flags = p.fileBox->writable ? 1u : 0u;
    if (p.fileBox->swmrWrite) flags |= 32u;
    outs[0] = Value::scalar(keel::as<keel::f64>(flags), ctx.engine->allocator());
}

void h5f_get_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_name");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_name");
    if (!p.fileBox) throwH5Error("H5F.get_name", "not associated with a file");
    outs[0] = Value::fromString(p.fileBox->path.as_ref(), ctx.engine->allocator());
}

void h5f_get_create_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_create_plist");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_create_plist", H5IdKind::File);
    const auto fi = p.fileBox->file.info();
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::FileCreate;
    hp->plist.fcpl.userblock_size = fi.userblock_size;
    hp->plist.fcpl.sizeof_addr = fi.sizeof_addr;
    hp->plist.fcpl.sizeof_size = fi.sizeof_size;
    hp->plist.fcpl.superblock_version_override = fi.superblock_version;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_get_access_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_access_plist");
    auto *mr = ctx.engine->allocator();
    keel::discard(requireValidH5Id(args[0], "H5F.get_access_plist", H5IdKind::File));
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::FileAccess;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_info");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_info");
    if (!p.fileBox) throwH5Error("H5F.get_info", "not associated with a file");
    const auto fi = p.fileBox->file.info();

    Value superSt = numkit::structs::create(mr);
    numkit::structs::setField(superSt, 0, "version", Value::scalar(keel::as<keel::f64>(fi.superblock_version), mr));
    numkit::structs::setField(superSt, 0, "super_size", Value::scalar(48.0, mr));
    numkit::structs::setField(superSt, 0, "super_ext_size", Value::scalar(0.0, mr));

    Value freeSt = numkit::structs::create(mr);
    numkit::structs::setField(freeSt, 0, "version", Value::scalar(0.0, mr));
    numkit::structs::setField(freeSt, 0, "meta_size", Value::scalar(0.0, mr));
    numkit::structs::setField(freeSt, 0, "tot_space", Value::scalar(0.0, mr));

    Value sohmSt = numkit::structs::create(mr);
    numkit::structs::setField(sohmSt, 0, "version", Value::scalar(0.0, mr));
    numkit::structs::setField(sohmSt, 0, "hdr_size", Value::scalar(0.0, mr));

    Value out = numkit::structs::create(mr);
    numkit::structs::setField(out, 0, "super", keel::move(superSt));
    numkit::structs::setField(out, 0, "free", keel::move(freeSt));
    numkit::structs::setField(out, 0, "sohm", keel::move(sohmSt));
    outs[0] = keel::move(out);
}

bool matchesObjTypesMask(const H5IdPayload &h, keel::i64 mask) noexcept
{
    if (!h.isValid()) return false;
    switch (h.kind) {
        case H5IdKind::File:     return (mask & 0x01) != 0;
        case H5IdKind::Dataset:  return (mask & 0x02) != 0;
        case H5IdKind::Group:    return (mask & 0x04) != 0;
        case H5IdKind::Datatype: return h.isCommittedType && ((mask & 0x08) != 0);
        case H5IdKind::Attr:     return (mask & 0x10) != 0;
        default:                 return false;
    }
}

void h5f_get_obj_count(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5F.get_obj_count");
    const keel::i64 typesMask = resolveConstOrInt(args[1], "H5F.get_obj_count");
    if (const H5IdPayload *fp = tryGetH5Id(args[0])) {
        if (!fp->isValid() || fp->kind != H5IdKind::File || !fp->fileBox) {
            throwH5Error("H5F.get_obj_count", "expected a valid file identifier");
        }
        keel::usize cnt = 0u;
        for (keel::usize i = 0; i < fp->fileBox->openHandles.size(); ++i) {
            const H5IdPayload *h = fp->fileBox->openHandles[i];
            if (h && matchesObjTypesMask(*h, typesMask)) ++cnt;
        }
        outs[0] = Value::scalar(keel::as<keel::f64>(cnt), ctx.engine->allocator());
        return;
    }
    keel::discard(resolveConstOrInt(args[0], "H5F.get_obj_count"));
    outs[0] = Value::scalar(0.0, ctx.engine->allocator());
}

void h5f_get_obj_ids(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5F.get_obj_ids");
    auto *mr = ctx.engine->allocator();
    const keel::i64 typesMask = resolveConstOrInt(args[1], "H5F.get_obj_ids");
    const keel::i64 maxObjsSigned = resolveConstOrInt(args[2], "H5F.get_obj_ids");
    const keel::usize maxObjs = (maxObjsSigned < 0) ? 65536u : keel::as<keel::usize>(maxObjsSigned);

    keel::Array<const H5IdPayload *> matched(mr);
    if (const H5IdPayload *fp = tryGetH5Id(args[0])) {
        if (!fp->isValid() || fp->kind != H5IdKind::File || !fp->fileBox) {
            throwH5Error("H5F.get_obj_ids", "expected a valid file identifier");
        }
        const keel::usize origLen = fp->fileBox->openHandles.size();
        for (keel::usize i = 0; i < origLen && matched.size() < maxObjs; ++i) {
            const H5IdPayload *h = fp->fileBox->openHandles[i];
            if (h && matchesObjTypesMask(*h, typesMask)) matched.push_back(h);
        }
    }

    outs[0] = Value::scalar(keel::as<keel::f64>(matched.size()), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        if (matched.empty()) {
            outs[1] = Value::Empty;
        } else if (matched.size() == 1u) {
            outs[1] = reopenHandleForPayload(*matched[0], mr);
        } else {
            Value list = numkit::cells::create(1u, matched.size(), mr);
            for (keel::usize i = 0; i < matched.size(); ++i) {
                numkit::cells::atMut(list, i) = reopenHandleForPayload(*matched[i], mr);
            }
            outs[1] = keel::move(list);
        }
    }
}

void h5f_get_mdc_config(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_mdc_config");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_mdc_config", H5IdKind::File);
    if (p.fileBox->mdcConfig.isStruct()) {
        outs[0] = p.fileBox->mdcConfig;
    } else {
        outs[0] = buildDefaultMdcConfigStruct(mr);
    }
}

void h5f_set_mdc_config(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5F.set_mdc_config");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.set_mdc_config", H5IdKind::File);
    if (!args[1].isStruct()) throwH5Error("H5F.set_mdc_config", "config must be a struct");
    p.fileBox->mdcConfig = args[1];
}

void h5f_get_mdc_hit_rate(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_mdc_hit_rate");
    keel::discard(requireValidH5Id(args[0], "H5F.get_mdc_hit_rate", H5IdKind::File));
    outs[0] = Value::scalar(1.0, ctx.engine->allocator());
}

void h5f_get_mdc_size(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_mdc_size");
    auto *mr = ctx.engine->allocator();
    keel::discard(requireValidH5Id(args[0], "H5F.get_mdc_size", H5IdKind::File));
    outs[0] = Value::scalar(33554432.0, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(335544.0, mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(0.0, mr);
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(0.0, mr);
}

void h5f_get_metadata_read_retry_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                      CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.get_metadata_read_retry_info");
    auto *mr = ctx.engine->allocator();
    keel::discard(requireValidH5Id(args[0], "H5F.get_metadata_read_retry_info", H5IdKind::File));
    Value cell = numkit::cells::create(21u, 1u, mr);
    for (keel::usize i = 0; i < 21u; ++i) numkit::cells::atMut(cell, i) = Value::Empty;
    outs[0] = keel::move(cell);
}

void h5f_start_swmr_write(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5F.start_swmr_write");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.start_swmr_write", H5IdKind::File);
    if (!p.fileBox->writable) throwH5Error("H5F.start_swmr_write", "file is not open for writing");
    auto err = p.fileBox->file.flush();
    if (err.is_err()) throwFromKeelError("H5F.start_swmr_write", err);
    p.fileBox->swmrWrite = true;
}

void h5f_mount(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 4u, "H5F.mount");
    auto *mr = ctx.engine->allocator();
    auto [parentBox, parentGrp] = resolveGroupLocation(args[0], "H5F.mount");
    const keel::String name = requireScalarText(args[1], "H5F.mount", "name");
    H5IdPayload &childFile = requireValidH5Id(args[2], "H5F.mount", H5IdKind::File);
    auto mGrp = parentGrp.open_group(name.as_ref());
    if (!mGrp.is_ok()) throwFromKeelError("H5F.mount", mGrp.error(), name.as_ref());

    MountedFileEntry m(mr);
    m.parentGroupAddr = mGrp->addr();
    m.mountName = name.clone(mr);
    m.childFile = childFile.fileBox;
    parentBox->mounts.push_back(keel::move(m));
}

void h5f_unmount(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5F.unmount");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5F.unmount", "name");
    keel::String parentDir(mr);
    keel::String leafName = name.clone(mr);
    keel::StringRef nmRef = name.as_ref();
    while (nmRef.size() > 1u && nmRef[nmRef.size() - 1u] == '/') nmRef = nmRef.substr(0u, nmRef.size() - 1u);
    keel::usize lastSlash = nmRef.size();
    for (keel::usize i = 0u; i < nmRef.size(); ++i) {
        if (nmRef[i] == '/') lastSlash = i;
    }
    keel::Arc<SharedFileBox> parentBox;
    keel::hdf5::Group parentGrp;
    if (lastSlash < nmRef.size()) {
        parentDir = keel::String::from((lastSlash == 0u) ? keel::StringRef("/") : nmRef.substr(0u, lastSlash), mr);
        leafName = keel::String::from(nmRef.substr(lastSlash + 1u), mr);
        auto t = resolveGroupAndRelPath(args[0], parentDir.as_ref(), "H5F.unmount", /*followLeafMount=*/true, mr);
        parentBox = keel::move(t.fileBox);
        parentGrp = (t.relPath.as_ref() == ".")
                        ? parentBox->file.deref_group(keel::hdf5::ObjectRef{t.baseGroup.addr()}).value()
                        : t.baseGroup.open_group(t.relPath.as_ref()).value();
    } else {
        auto [b, g] = resolveGroupLocation(args[0], "H5F.unmount", nullptr, /*followMount=*/false);
        parentBox = keel::move(b);
        parentGrp = keel::move(g);
    }

    auto mGrp = (leafName.empty() || leafName == ".")
                    ? parentBox->file.deref_group(keel::hdf5::ObjectRef{parentGrp.addr()})
                    : parentGrp.open_group(leafName.as_ref());
    if (!mGrp.is_ok()) throwFromKeelError("H5F.unmount", mGrp.error(), name.as_ref());

    for (keel::usize i = 0; i < parentBox->mounts.size(); ++i) {
        if (parentBox->mounts[i].parentGroupAddr == mGrp->addr()) {
            parentBox->mounts[i] = keel::move(parentBox->mounts.back());
            parentBox->mounts.pop_back();
            return;
        }
    }
    throwH5Error("H5F.unmount", "no file mounted at specified group", "notMounted");
}

constexpr BuiltinEntry kH5fEntries[] = {
    {"H5F.create",                       &h5f_create},
    {"H5F.open",                         &h5f_open},
    {"H5F.reopen",                       &h5f_reopen},
    {"H5F.close",                        &h5f_close},
    {"H5F.flush",                        &h5f_flush},
    {"H5F.is_hdf5",                      &h5f_is_hdf5},
    {"H5F.get_filesize",                 &h5f_get_filesize},
    {"H5F.get_freespace",                &h5f_get_freespace},
    {"H5F.get_intent",                   &h5f_get_intent},
    {"H5F.get_name",                     &h5f_get_name},
    {"H5F.get_create_plist",             &h5f_get_create_plist},
    {"H5F.get_access_plist",             &h5f_get_access_plist},
    {"H5F.get_info",                     &h5f_get_info},
    {"H5F.get_obj_count",                &h5f_get_obj_count},
    {"H5F.get_obj_ids",                  &h5f_get_obj_ids},
    {"H5F.get_mdc_config",               &h5f_get_mdc_config},
    {"H5F.set_mdc_config",               &h5f_set_mdc_config},
    {"H5F.get_mdc_hit_rate",             &h5f_get_mdc_hit_rate},
    {"H5F.get_mdc_size",                 &h5f_get_mdc_size},
    {"H5F.get_metadata_read_retry_info", &h5f_get_metadata_read_retry_info},
    {"H5F.start_swmr_write",             &h5f_start_swmr_write},
    {"H5F.mount",                        &h5f_mount},
    {"H5F.unmount",                      &h5f_unmount},
};

} // namespace

void registerHdf5LowH5f(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5fEntries, sizeof(kH5fEntries) / sizeof(kH5fEntries[0])));
}

} // namespace numkit::hdf5::low
