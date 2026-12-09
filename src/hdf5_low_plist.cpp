// src/hdf5_low_plist.cpp
//
// Low-level HDF5 `H5P` core, file, group, and link property list operations.

#include "hdf5_low_helpers.hpp"

#include <keel/arena.h>

namespace numkit::hdf5::low {

namespace {

PListKind parsePListClass(const Value &v, keel::StringRef fnName)
{
    if (const H5IdPayload *p = tryGetH5Id(v)) {
        if (p->isValid() && p->kind == H5IdKind::PropList) return p->plist.cls;
    }
    const keel::i64 c = resolveConstOrInt(v, fnName);
    switch (c) {
        case kH5P_FILE_CREATE:      return PListKind::FileCreate;
        case kH5P_FILE_ACCESS:      return PListKind::FileAccess;
        case kH5P_GROUP_CREATE:     return PListKind::GroupCreate;
        case kH5P_GROUP_ACCESS:     return PListKind::LinkAccess;
        case kH5P_LINK_CREATE:      return PListKind::LinkCreate;
        case kH5P_LINK_ACCESS:      return PListKind::LinkAccess;
        case kH5P_DATASET_CREATE:   return PListKind::DatasetCreate;
        case kH5P_DATASET_ACCESS:   return PListKind::DatasetAccess;
        case kH5P_DATASET_XFER:     return PListKind::DatasetXfer;
        case kH5P_ATTRIBUTE_CREATE: return PListKind::AttributeCreate;
        case kH5P_STRING_CREATE:    return PListKind::AttributeCreate;
        case kH5P_OBJECT_COPY:      return PListKind::ObjectCopy;
        case kH5P_OBJECT_CREATE:    return PListKind::DatasetCreate;
        case kH5P_DATATYPE_CREATE:  return PListKind::DatatypeCreate;
        case kH5P_DATATYPE_ACCESS:  return PListKind::LinkAccess;
        case kH5P_FILE_MOUNT:       return PListKind::LinkAccess;
        default: break;
    }
    throwH5Error(fnName, "unrecognized property list class", "badPlistClass");
}

void h5p_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.create");
    auto *mr = ctx.engine->allocator();
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = parsePListClass(args[0], "H5P.create");
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5p_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.copy");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &src = requireValidH5Id(args[0], "H5P.copy", H5IdKind::PropList);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist = src.plist.clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5p_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.close");
    if (isDefaultPlistArg(args[0], "H5P.close")) return;
    requireValidH5Id(args[0], "H5P.close", H5IdKind::PropList).closeNow();
}

void h5p_close_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.close_class");
    if (H5IdPayload *p = tryGetH5Id(args[0])) p->closeNow();
}

void h5p_equal(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.equal");
    if (tryGetH5Id(args[0]) == nullptr && tryGetH5Id(args[1]) == nullptr) {
        const keel::i64 ca = resolveConstOrInt(args[0], "H5P.equal");
        const keel::i64 cb = resolveConstOrInt(args[1], "H5P.equal");
        outs[0] = Value::scalar((ca == cb) ? 1.0 : 0.0, ctx.engine->allocator());
        return;
    }
    const H5IdPayload &a = requireValidH5Id(args[0], "H5P.equal", H5IdKind::PropList);
    const H5IdPayload &b = requireValidH5Id(args[1], "H5P.equal", H5IdKind::PropList);
    outs[0] = Value::scalar((a.plist.cls == b.plist.cls) ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_get_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_class");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_class", H5IdKind::PropList);
    const keel::i64 code = kH5P_FILE_CREATE - keel::as<keel::i64>(keel::to_underlying(p.plist.cls));
    outs[0] = Value::scalar(keel::as<keel::f64>(code), ctx.engine->allocator());
}

void h5p_get_class_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_class_name");
    const PListKind k = parsePListClass(args[0], "H5P.get_class_name");
    keel::StringRef nm = "dataset create";
    switch (k) {
        case PListKind::FileCreate:      nm = "file create"; break;
        case PListKind::FileAccess:      nm = "file access"; break;
        case PListKind::GroupCreate:     nm = "group create"; break;
        case PListKind::LinkCreate:      nm = "link create"; break;
        case PListKind::LinkAccess:      nm = "link access"; break;
        case PListKind::DatasetCreate:   nm = "dataset create"; break;
        case PListKind::DatasetAccess:   nm = "dataset access"; break;
        case PListKind::DatasetXfer:     nm = "data transfer"; break;
        case PListKind::AttributeCreate: nm = "attribute create"; break;
        case PListKind::ObjectCopy:      nm = "object copy"; break;
        case PListKind::DatatypeCreate:  nm = "datatype create"; break;
    }
    outs[0] = Value::fromString(nm, ctx.engine->allocator());
}

void h5p_get_class_parent(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_class_parent");
    const PListKind k = parsePListClass(args[0], "H5P.get_class_parent");
    keel::i64 parent = kH5P_ROOT;
    if (k == PListKind::FileCreate || k == PListKind::GroupCreate || k == PListKind::DatasetCreate ||
        k == PListKind::DatatypeCreate) {
        parent = kH5P_OBJECT_CREATE;
    } else if (k == PListKind::LinkCreate || k == PListKind::AttributeCreate) {
        parent = kH5P_STRING_CREATE;
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(parent), ctx.engine->allocator());
}

void h5p_isa_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.isa_class");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.isa_class", H5IdKind::PropList);
    const PListKind want = parsePListClass(args[1], "H5P.isa_class");
    outs[0] = Value::scalar((p.plist.cls == want) ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_set_userblock(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_userblock");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_userblock", H5IdKind::PropList);
    const keel::u64 sz = keel::as<keel::u64>(args[1].toScalar());
    if (sz != 0u && (sz < 512u || (sz & (sz - 1u)) != 0u)) {
        throwH5Error("H5P.set_userblock", "userblock size must be 0 or a power of two >= 512", "badUserblock");
    }
    p.plist.fcpl.userblock_size = sz;
}

void h5p_get_userblock(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_userblock");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_userblock", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.userblock_size), ctx.engine->allocator());
}

void h5p_set_sizes(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_sizes");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_sizes", H5IdKind::PropList);
    p.plist.fcpl.sizeof_addr = keel::as<keel::u8>(args[1].toScalar());
    p.plist.fcpl.sizeof_size = keel::as<keel::u8>(args[2].toScalar());
}

void h5p_get_sizes(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_sizes");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_sizes", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.sizeof_addr), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.sizeof_size), mr);
    }
}

void h5p_set_sym_k(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_sym_k");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_sym_k", H5IdKind::PropList);
    p.plist.fcpl.group_btree_k = keel::as<keel::u16>(args[1].toScalar());
    p.plist.fcpl.sym_leaf_k = keel::as<keel::u16>(args[2].toScalar());
}

void h5p_get_sym_k(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_sym_k");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_sym_k", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.group_btree_k), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.sym_leaf_k), mr);
    }
}

void h5p_set_istore_k(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_istore_k");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_istore_k", H5IdKind::PropList);
    p.plist.fcpl.istore_k = keel::as<keel::u16>(args[1].toScalar());
}

void h5p_get_istore_k(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_istore_k");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_istore_k", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.istore_k), ctx.engine->allocator());
}

void h5p_get_version(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_version");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_version", H5IdKind::PropList);
    const keel::u8 sbVer = (p.plist.fcpl.superblock_version_override != 0xFFu)
                               ? p.plist.fcpl.superblock_version_override
                               : 2u;
    outs[0] = Value::scalar(keel::as<keel::f64>(sbVer), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(0.0, mr);
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(0.0, mr);
}

void h5p_set_libver_bounds(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_libver_bounds");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_libver_bounds", H5IdKind::PropList);
    const keel::i64 lo = resolveConstOrInt(args[1], "H5P.set_libver_bounds");
    const keel::i64 hi = resolveConstOrInt(args[2], "H5P.set_libver_bounds");
    if (lo < 0 || lo > 4 || hi < 1 || hi > 4 || lo > hi) {
        throwH5Error("H5P.set_libver_bounds", "invalid libver bounds (high must be >= H5F_LIBVER_V18 and >= low)",
                     "badLibver");
    }
    p.plist.fapl.libver_low = keel::from_underlying<keel::hdf5::LibVer>(keel::as<keel::u8>(lo));
    p.plist.fapl.libver_high = keel::from_underlying<keel::hdf5::LibVer>(keel::as<keel::u8>(hi));
}

void h5p_get_libver_bounds(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                           CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_libver_bounds");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_libver_bounds", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.fapl.libver_low)), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.fapl.libver_high)), mr);
    }
}

void h5p_set_alignment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_alignment");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_alignment", H5IdKind::PropList);
    p.plist.fapl.alignment_threshold = keel::as<keel::u64>(args[1].toScalar());
    p.plist.fapl.alignment_value = keel::as<keel::u64>(args[2].toScalar());
}

void h5p_get_alignment(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_alignment");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_alignment", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fapl.alignment_threshold), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.fapl.alignment_value), mr);
    }
}

void h5p_set_create_intermediate_group(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_create_intermediate_group");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_create_intermediate_group", H5IdKind::PropList);
    p.plist.lcpl.create_intermediate_groups = (args[1].isLogical() ? args[1].toBool() : (args[1].toScalar() != 0.0));
}

void h5p_get_create_intermediate_group(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                       CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_create_intermediate_group");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_create_intermediate_group", H5IdKind::PropList);
    outs[0] = Value::scalar(p.plist.lcpl.create_intermediate_groups ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_set_char_encoding(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_char_encoding");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_char_encoding", H5IdKind::PropList);
    const keel::i64 enc = resolveConstOrInt(args[1], "H5P.set_char_encoding");
    const auto ce = (enc == 1) ? keel::hdf5::CharEncoding::Utf8 : keel::hdf5::CharEncoding::Ascii;
    p.plist.lcpl.char_encoding = ce;
    p.plist.acpl.char_encoding = ce;
}

void h5p_get_char_encoding(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_char_encoding");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_char_encoding", H5IdKind::PropList);
    const auto ce = (p.plist.cls == PListKind::AttributeCreate) ? p.plist.acpl.char_encoding : p.plist.lcpl.char_encoding;
    outs[0] = Value::scalar((ce == keel::hdf5::CharEncoding::Utf8) ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_set_link_creation_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_link_creation_order");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_link_creation_order", H5IdKind::PropList);
    const keel::i64 flags = resolveConstOrInt(args[1], "H5P.set_link_creation_order");
    p.plist.gcpl.track_link_creation_order = ((flags & 0x01) != 0);
    p.plist.gcpl.index_link_creation_order = ((flags & 0x02) != 0);
}

void h5p_get_link_creation_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_link_creation_order");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_link_creation_order", H5IdKind::PropList);
    keel::u32 flags = 0u;
    if (p.plist.gcpl.track_link_creation_order) flags |= 0x01u;
    if (p.plist.gcpl.index_link_creation_order) flags |= 0x02u;
    outs[0] = Value::scalar(keel::as<keel::f64>(flags), ctx.engine->allocator());
}

void h5p_set_link_phase_change(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_link_phase_change");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_link_phase_change", H5IdKind::PropList);
    p.plist.gcpl.max_compact_links = keel::as<keel::u16>(args[1].toScalar());
    p.plist.gcpl.min_dense_links = keel::as<keel::u16>(args[2].toScalar());
}

void h5p_get_link_phase_change(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                               CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_link_phase_change");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_link_phase_change", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.gcpl.max_compact_links), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.gcpl.min_dense_links), mr);
    }
}

void h5p_set_attr_creation_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_attr_creation_order");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_attr_creation_order", H5IdKind::PropList);
    const keel::i64 flags = resolveConstOrInt(args[1], "H5P.set_attr_creation_order");
    p.plist.gcpl.track_attr_creation_order = ((flags & 0x01) != 0);
    p.plist.gcpl.index_attr_creation_order = ((flags & 0x02) != 0);
    p.plist.dcpl.track_attr_creation_order = ((flags & 0x01) != 0);
    p.plist.dcpl.index_attr_creation_order = ((flags & 0x02) != 0);
}

void h5p_get_attr_creation_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_attr_creation_order");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_attr_creation_order", H5IdKind::PropList);
    keel::u32 flags = 0u;
    if (p.plist.dcpl.track_attr_creation_order || p.plist.gcpl.track_attr_creation_order) flags |= 0x01u;
    if (p.plist.dcpl.index_attr_creation_order || p.plist.gcpl.index_attr_creation_order) flags |= 0x02u;
    outs[0] = Value::scalar(keel::as<keel::f64>(flags), ctx.engine->allocator());
}

void h5p_set_attr_phase_change(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_attr_phase_change");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_attr_phase_change", H5IdKind::PropList);
    const keel::u16 mc = keel::as<keel::u16>(args[1].toScalar());
    const keel::u16 md = keel::as<keel::u16>(args[2].toScalar());
    p.plist.gcpl.max_compact_attrs = mc;
    p.plist.gcpl.min_dense_attrs = md;
    p.plist.dcpl.max_compact_attrs = mc;
    p.plist.dcpl.min_dense_attrs = md;
}

void h5p_get_attr_phase_change(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                               CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_attr_phase_change");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_attr_phase_change", H5IdKind::PropList);
    const keel::u16 mc = (p.plist.cls == PListKind::GroupCreate) ? p.plist.gcpl.max_compact_attrs
                                                                 : p.plist.dcpl.max_compact_attrs;
    const keel::u16 md = (p.plist.cls == PListKind::GroupCreate) ? p.plist.gcpl.min_dense_attrs
                                                                 : p.plist.dcpl.min_dense_attrs;
    outs[0] = Value::scalar(keel::as<keel::f64>(mc), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(md), mr);
}

void h5p_set_chunk_cache(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 4u, 4u, "H5P.set_chunk_cache");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_chunk_cache", H5IdKind::PropList);
    p.plist.dapl.chunk_cache_slots = keel::as<keel::usize>(args[1].toScalar());
    p.plist.dapl.chunk_cache_bytes = keel::as<keel::usize>(args[2].toScalar());
    p.plist.fapl.chunk_cache_slots = p.plist.dapl.chunk_cache_slots;
    p.plist.fapl.chunk_cache_bytes = p.plist.dapl.chunk_cache_bytes;
    p.plist.cacheW0 = args[3].toScalar();
}

void h5p_get_chunk_cache(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_chunk_cache");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_chunk_cache", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.dapl.chunk_cache_slots), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.dapl.chunk_cache_bytes), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(p.plist.cacheW0, mr);
}

constexpr BuiltinEntry kH5PlistEntries[] = {
    {"H5P.create",                        &h5p_create},
    {"H5P.copy",                          &h5p_copy},
    {"H5P.close",                         &h5p_close},
    {"H5P.close_class",                   &h5p_close_class},
    {"H5P.equal",                         &h5p_equal},
    {"H5P.get_class",                     &h5p_get_class},
    {"H5P.get_class_name",                &h5p_get_class_name},
    {"H5P.get_class_parent",              &h5p_get_class_parent},
    {"H5P.isa_class",                     &h5p_isa_class},
    {"H5P.set_userblock",                 &h5p_set_userblock},
    {"H5P.get_userblock",                 &h5p_get_userblock},
    {"H5P.set_sizes",                     &h5p_set_sizes},
    {"H5P.get_sizes",                     &h5p_get_sizes},
    {"H5P.set_sym_k",                     &h5p_set_sym_k},
    {"H5P.get_sym_k",                     &h5p_get_sym_k},
    {"H5P.set_istore_k",                  &h5p_set_istore_k},
    {"H5P.get_istore_k",                  &h5p_get_istore_k},
    {"H5P.get_version",                   &h5p_get_version},
    {"H5P.set_libver_bounds",             &h5p_set_libver_bounds},
    {"H5P.get_libver_bounds",             &h5p_get_libver_bounds},
    {"H5P.set_alignment",                 &h5p_set_alignment},
    {"H5P.get_alignment",                 &h5p_get_alignment},
    {"H5P.set_create_intermediate_group", &h5p_set_create_intermediate_group},
    {"H5P.get_create_intermediate_group", &h5p_get_create_intermediate_group},
    {"H5P.set_char_encoding",             &h5p_set_char_encoding},
    {"H5P.get_char_encoding",             &h5p_get_char_encoding},
    {"H5P.set_link_creation_order",       &h5p_set_link_creation_order},
    {"H5P.get_link_creation_order",       &h5p_get_link_creation_order},
    {"H5P.set_link_phase_change",         &h5p_set_link_phase_change},
    {"H5P.get_link_phase_change",         &h5p_get_link_phase_change},
    {"H5P.set_attr_creation_order",       &h5p_set_attr_creation_order},
    {"H5P.get_attr_creation_order",       &h5p_get_attr_creation_order},
    {"H5P.set_attr_phase_change",         &h5p_set_attr_phase_change},
    {"H5P.get_attr_phase_change",         &h5p_get_attr_phase_change},
    {"H5P.set_chunk_cache",               &h5p_set_chunk_cache},
    {"H5P.get_chunk_cache",               &h5p_get_chunk_cache},
};

} // namespace

void registerHdf5LowPlist(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5PlistEntries, sizeof(kH5PlistEntries) / sizeof(kH5PlistEntries[0])));
}

} // namespace numkit::hdf5::low
