// src/hdf5_low_h5t_compound.cpp
//
// Low-level HDF5 `H5T` Compound, Enum, Array, and Variable-Length Datatype operations.

#include "hdf5_low_helpers.hpp"
#include <keel/array.h>

namespace numkit::hdf5::low {

namespace {

void h5t_vlen_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.vlen_create");
    auto *mr = ctx.engine->allocator();
    auto base = resolveDatatypeArg(args[0], mr, "H5T.vlen_create");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::hdf5::Datatype::vlen_sequence(keel::move(base), mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_array_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 4u, "H5T.array_create");
    auto *mr = ctx.engine->allocator();
    auto base = resolveDatatypeArg(args[0], mr, "H5T.array_create");
    const Value &dimsArg = (args.size() >= 3u) ? args[2] : args[1];
    const auto dims = extractH5DimsVec(dimsArg, "H5T.array_create", false, mr);
    if (args.size() >= 3u) {
        const keel::usize rank = keel::as<keel::usize>(args[1].toScalar());
        if (dims.size() != rank) {
            throwH5Error("H5T.array_create", "h5_dims length must equal rank", "rankMismatch");
        }
    }
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::hdf5::Datatype::array_type(keel::move(base), dims.as_ref(), mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_get_array_ndims(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_array_ndims");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_array_ndims");
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.array_dims.size()), mr);
}

void h5t_get_array_dims(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_array_dims");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_array_dims");
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.array_dims.size()), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        Value v = Value::matrix(1u, dt.array_dims.size(), ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < dt.array_dims.size(); ++i) {
            v.dataMut<keel::f64>()[i] = keel::as<keel::f64>(dt.array_dims[i]);
        }
        outs[1] = keel::move(v);
    }
}

void h5t_insert(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 4u, "H5T.insert");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.insert", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.insert", "datatype is locked");
    const keel::String fname = requireScalarText(args[1], "H5T.insert", "name");
    const keel::u32 off = keel::as<keel::u32>(args[2].toScalar());
    auto fdt = resolveDatatypeArg(args[3], mr, "H5T.insert");
    auto err = p.datatype.compound_insert(fname.as_ref(), off, keel::move(fdt));
    if (err.is_err()) throwFromKeelError("H5T.insert", err);
}

void h5t_pack(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.pack");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.pack", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.pack", "datatype is locked");
    p.datatype.compound_pack();
}

void h5t_get_nmembers(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_nmembers");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_nmembers");
    const keel::usize n = (dt.kind == keel::hdf5::TypeClass::Enum) ? dt.enum_members.size() : dt.members.size();
    outs[0] = Value::scalar(keel::as<keel::f64>(n), mr);
}

void h5t_get_member_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.get_member_name");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_name");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (dt.kind == keel::hdf5::TypeClass::Enum) {
        if (idx >= dt.enum_members.size()) throwH5Error("H5T.get_member_name", "member index out of range");
        outs[0] = Value::fromString(dt.enum_members[idx].name.as_ref(), mr);
        return;
    }
    if (idx >= dt.members.size()) throwH5Error("H5T.get_member_name", "member index out of range");
    outs[0] = Value::fromString(dt.members[idx].name.as_ref(), mr);
}

void h5t_get_member_index(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.get_member_index");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_index");
    const keel::String nm = requireScalarText(args[1], "H5T.get_member_index", "member_name");
    if (dt.kind == keel::hdf5::TypeClass::Enum) {
        for (keel::usize i = 0; i < dt.enum_members.size(); ++i) {
            if (dt.enum_members[i].name.as_ref() == nm.as_ref()) {
                outs[0] = Value::scalar(keel::as<keel::f64>(i), mr);
                return;
            }
        }
        throwH5Error("H5T.get_member_index", "enum member not found");
    }
    const auto idx = dt.find_member(nm.as_ref());
    if (!idx.has_value()) throwH5Error("H5T.get_member_index", "compound member not found");
    outs[0] = Value::scalar(keel::as<keel::f64>(*idx), mr);
}

void h5t_get_member_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.get_member_offset");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_offset");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= dt.members.size()) throwH5Error("H5T.get_member_offset", "member index out of range");
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.members[idx].byte_offset), mr);
}

void h5t_get_member_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.get_member_class");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_class");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= dt.members.size() || !dt.members[idx].type) throwH5Error("H5T.get_member_class", "member out of range");
    const auto &mt = *dt.members[idx].type;
    outs[0] = Value::scalar(mt.is_vlen_string() ? 3.0 : keel::as<keel::f64>(keel::to_underlying(mt.kind)), mr);
}

void h5t_get_member_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.get_member_type");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_type");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= dt.members.size() || !dt.members[idx].type) throwH5Error("H5T.get_member_type", "member out of range");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = dt.members[idx].type->clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_enum_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.enum_create");
    auto *mr = ctx.engine->allocator();
    auto base = resolveDatatypeArg(args[0], mr, "H5T.enum_create");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::hdf5::Datatype::enum_empty(keel::move(base), mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_enum_insert(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5T.enum_insert");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.enum_insert", H5IdKind::Datatype);
    if (!p.datatype.base_type) throwH5Error("H5T.enum_insert", "not an enum datatype");
    const keel::String nm = requireScalarText(args[1], "H5T.enum_insert", "name");
    const keel::f64 val = args[2].toScalar();
    keel::Array<keel::u8> raw(mr);
    raw.resize(p.datatype.base_type->byte_size, 0u);
    auto cerr = keel::hdf5::convert_elements(
        keel::hdf5::Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8 *>(&val), 8u),
        *p.datatype.base_type, raw.as_mut_ref(), 1u);
    if (cerr.is_err()) throwFromKeelError("H5T.enum_insert", cerr);
    auto err = p.datatype.enum_insert(nm.as_ref(), raw.as_ref());
    if (err.is_err()) throwFromKeelError("H5T.enum_insert", err);
}

void h5t_enum_nameof(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5T.enum_nameof");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.enum_nameof");
    if (!dt.base_type) throwH5Error("H5T.enum_nameof", "not an enum datatype");
    const keel::f64 val = args[1].toScalar();
    keel::Array<keel::u8> raw(mr);
    raw.resize(dt.base_type->byte_size, 0u);
    keel::discard(keel::hdf5::convert_elements(
        keel::hdf5::Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8 *>(&val), 8u), *dt.base_type,
        raw.as_mut_ref(), 1u));
    for (keel::usize i = 0; i < dt.enum_members.size(); ++i) {
        if (dt.enum_members[i].raw_value.size() == raw.size() &&
            keel::mem_eq(dt.enum_members[i].raw_value.data(), raw.data(), raw.size())) {
            outs[0] = Value::fromString(dt.enum_members[i].name.as_ref(), mr);
            return;
        }
    }
    throwH5Error("H5T.enum_nameof", "enum value not found");
}

void h5t_enum_valueof(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.enum_valueof");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.enum_valueof");
    if (!dt.base_type) throwH5Error("H5T.enum_valueof", "not an enum datatype");
    const keel::String nm = requireScalarText(args[1], "H5T.enum_valueof", "name");
    for (keel::usize i = 0; i < dt.enum_members.size(); ++i) {
        if (dt.enum_members[i].name.as_ref() == nm.as_ref()) {
            const keel::usize oneDims[2] = {1u, 1u};
            outs[0] = decodeMemoryElementsToValue(*dt.base_type, dt.enum_members[i].raw_value.as_ref(),
                                                  keel::ArrayRef<const keel::usize>(oneDims, 2u), nullptr, nullptr,
                                                  nullptr, false, mr, "H5T.enum_valueof");
            return;
        }
    }
    throwH5Error("H5T.enum_valueof", "enum member not found");
}

void h5t_get_member_value(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.get_member_value");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_value");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (!dt.base_type || idx >= dt.enum_members.size()) throwH5Error("H5T.get_member_value", "index out of range");
    const keel::usize oneDims[2] = {1u, 1u};
    outs[0] = decodeMemoryElementsToValue(*dt.base_type, dt.enum_members[idx].raw_value.as_ref(),
                                          keel::ArrayRef<const keel::usize>(oneDims, 2u), nullptr, nullptr, nullptr,
                                          false, mr, "H5T.get_member_value");
}

constexpr BuiltinEntry kH5tCompoundEntries[] = {
    {"H5T.vlen_create",      &h5t_vlen_create},
    {"H5T.array_create",     &h5t_array_create},
    {"H5T.get_array_ndims",  &h5t_get_array_ndims},
    {"H5T.get_array_dims",   &h5t_get_array_dims},
    {"H5T.insert",           &h5t_insert},
    {"H5T.pack",             &h5t_pack},
    {"H5T.get_nmembers",     &h5t_get_nmembers},
    {"H5T.get_member_name",  &h5t_get_member_name},
    {"H5T.get_member_index", &h5t_get_member_index},
    {"H5T.get_member_offset",&h5t_get_member_offset},
    {"H5T.get_member_class", &h5t_get_member_class},
    {"H5T.get_member_type",  &h5t_get_member_type},
    {"H5T.enum_create",      &h5t_enum_create},
    {"H5T.enum_insert",      &h5t_enum_insert},
    {"H5T.enum_nameof",      &h5t_enum_nameof},
    {"H5T.enum_valueof",     &h5t_enum_valueof},
    {"H5T.get_member_value", &h5t_get_member_value},
};

} // namespace

void registerHdf5LowH5tCompound(PluginContext &ctx)
{
    ctx.registerFunctions(
        keel::ArrayRef<BuiltinEntry>(kH5tCompoundEntries, sizeof(kH5tCompoundEntries) / sizeof(kH5tCompoundEntries[0])));
}

} // namespace numkit::hdf5::low
