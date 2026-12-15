// src/hdf5_low_plist_dcpl.cpp
//
// Low-level HDF5 `H5P` dataset creation property list (layout, chunk,
// filter, fill-value, external segment, and virtual dataset) operations.

#include "hdf5_low_helpers.hpp"

#include <keel/arena.h>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::hdf5::low {

namespace {

void h5p_set_chunk(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_chunk");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_chunk", H5IdKind::PropList);
    const auto cdims = extractH5DimsVec(args[1], "H5P.set_chunk", false, ctx.engine->allocator());
    p.plist.dcpl.set_chunk(cdims.as_ref());
}

void h5p_get_chunk(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_chunk");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_chunk", H5IdKind::PropList);
    const auto &cd = p.plist.dcpl.chunk_dims;
    outs[0] = Value::scalar(keel::as<keel::f64>(cd.size()), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        Value v = Value::matrix(1u, cd.size(), ValueType::DOUBLE, mr);
        keel::f64 *dst = v.dataMut<keel::f64>();
        for (keel::usize i = 0; i < cd.size(); ++i) dst[i] = keel::as<keel::f64>(cd[i]);
        outs[1] = keel::move(v);
    }
}

void h5p_set_chunk_opts(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_chunk_opts");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_chunk_opts", H5IdKind::PropList);
    p.plist.chunkOpts = keel::as<keel::u32>(resolveConstOrInt(args[1], "H5P.set_chunk_opts"));
}

void h5p_get_chunk_opts(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_chunk_opts");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_chunk_opts", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.chunkOpts), ctx.engine->allocator());
}

void h5p_set_layout(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_layout");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_layout", H5IdKind::PropList);
    const keel::i64 lc = resolveConstOrInt(args[1], "H5P.set_layout");
    if (lc < 0 || lc > 3) throwH5Error("H5P.set_layout", "invalid layout class");
    p.plist.dcpl.layout = keel::from_underlying<keel::hdf5::LayoutClass>(keel::as<keel::u8>(lc));
}

void h5p_get_layout(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_layout");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_layout", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.dcpl.layout)), ctx.engine->allocator());
}

void h5p_set_deflate(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_deflate");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_deflate", H5IdKind::PropList);
    p.plist.dcpl.filters.add_deflate(keel::as<keel::u32>(args[1].toScalar()));
}

void h5p_set_shuffle(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.set_shuffle");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_shuffle", H5IdKind::PropList);
    p.plist.dcpl.filters.add_shuffle();
}

void h5p_set_fletcher32(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.set_fletcher32");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fletcher32", H5IdKind::PropList);
    p.plist.dcpl.filters.add_fletcher32();
}

void h5p_set_nbit(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.set_nbit");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_nbit", H5IdKind::PropList);
    p.plist.dcpl.filters.add_nbit();
}

void h5p_set_scaleoffset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_scaleoffset");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_scaleoffset", H5IdKind::PropList);
    const keel::i64 st = resolveConstOrInt(args[1], "H5P.set_scaleoffset");
    const keel::i32 sf = keel::as<keel::i32>(args[2].toScalar());
    p.plist.dcpl.filters.add_scaleoffset(
        keel::from_underlying<keel::hdf5::ScaleOffsetType>(keel::as<keel::u32>(st)), sf);
}

void h5p_set_szip(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_szip");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_szip", H5IdKind::PropList);
    const keel::u32 optMask = keel::as<keel::u32>(resolveConstOrInt(args[1], "H5P.set_szip"));
    const keel::u32 ppb = keel::as<keel::u32>(args[2].toScalar());
    keel::hdf5::FilterSpec fs(mr);
    fs.id = keel::hdf5::FilterId::kSzip;
    fs.flags = 0u;
    fs.name = keel::String::from("szip", mr);
    fs.cd_values.push_back(optMask);
    fs.cd_values.push_back(ppb);
    p.plist.dcpl.filters.filters.push_back(keel::move(fs));
}

void h5p_set_filter(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 4u, "H5P.set_filter");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_filter", H5IdKind::PropList);
    const keel::u16 fid = keel::as<keel::u16>(resolveConstOrInt(args[1], "H5P.set_filter"));
    const keel::u16 flags = keel::as<keel::u16>(resolveConstOrInt(args[2], "H5P.set_filter"));
    keel::hdf5::FilterSpec fs(mr);
    fs.id = fid;
    fs.flags = flags;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cdD = numkit::coerce::viewDouble(args[3], scratch);
    for (keel::usize i = 0; i < args[3].numel(); ++i) {
        fs.cd_values.push_back(keel::as<keel::u32>(cdD[i]));
    }
    p.plist.dcpl.filters.filters.push_back(keel::move(fs));
}

void h5p_modify_filter(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 4u, 4u, "H5P.modify_filter");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.modify_filter", H5IdKind::PropList);
    const keel::u16 fid = keel::as<keel::u16>(resolveConstOrInt(args[1], "H5P.modify_filter"));
    const keel::u16 flags = keel::as<keel::u16>(resolveConstOrInt(args[2], "H5P.modify_filter"));
    for (keel::usize i = 0; i < p.plist.dcpl.filters.filters.size(); ++i) {
        auto &fs = p.plist.dcpl.filters.filters[i];
        if (fs.id == fid) {
            fs.flags = flags;
            fs.cd_values.clear();
            keel::ArenaTemp scratch = keel::get_scratch();
            const auto cdD = numkit::coerce::viewDouble(args[3], scratch);
            for (keel::usize k = 0; k < args[3].numel(); ++k) {
                fs.cd_values.push_back(keel::as<keel::u32>(cdD[k]));
            }
            return;
        }
    }
    throwH5Error("H5P.modify_filter", "filter not found in pipeline", "filterNotFound");
}

void h5p_remove_filter(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.remove_filter");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.remove_filter", H5IdKind::PropList);
    const keel::i64 fid = resolveConstOrInt(args[1], "H5P.remove_filter");
    if (fid == 0) {
        p.plist.dcpl.filters.filters.clear();
        return;
    }
    auto &vec = p.plist.dcpl.filters.filters;
    for (keel::usize i = 0; i < vec.size(); ++i) {
        if (vec[i].id == keel::as<keel::u16>(fid)) {
            for (keel::usize j = i + 1u; j < vec.size(); ++j) vec[j - 1u] = keel::move(vec[j]);
            vec.pop_back();
            return;
        }
    }
    throwH5Error("H5P.remove_filter", "filter not found in pipeline", "filterNotFound");
}

void h5p_all_filters_avail(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.all_filters_avail");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.all_filters_avail", H5IdKind::PropList);
    bool allOk = true;
    for (keel::usize i = 0; i < p.plist.dcpl.filters.filters.size(); ++i) {
        if (!keel::hdf5::is_builtin_filter_available(p.plist.dcpl.filters.filters[i].id)) {
            allOk = false;
            break;
        }
    }
    outs[0] = Value::logicalScalar(allOk, ctx.engine->allocator());
}

void h5p_get_nfilters(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_nfilters");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_nfilters", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.dcpl.filters.size()), ctx.engine->allocator());
}

void h5p_get_filter(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.get_filter");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_filter", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.filters.size()) throwH5Error("H5P.get_filter", "filter index out of range");
    const auto &fs = p.plist.dcpl.filters.filters[idx];

    outs[0] = Value::scalar(keel::as<keel::f64>(fs.id), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(fs.flags), mr);
    if (nargout >= 3u && outs.size() >= 3u) {
        Value cd = Value::matrix(1u, fs.cd_values.size(), ValueType::DOUBLE, mr);
        keel::f64 *dst = cd.dataMut<keel::f64>();
        for (keel::usize i = 0; i < fs.cd_values.size(); ++i) dst[i] = keel::as<keel::f64>(fs.cd_values[i]);
        outs[2] = keel::move(cd);
    }
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::fromString(fs.name.as_ref(), mr);
    if (nargout >= 5u && outs.size() >= 5u) outs[4] = Value::scalar(3.0, mr);
}

void h5p_get_filter_by_id(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                          CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.get_filter_by_id");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_filter_by_id", H5IdKind::PropList);
    const keel::u16 fid = keel::as<keel::u16>(resolveConstOrInt(args[1], "H5P.get_filter_by_id"));
    for (keel::usize idx = 0; idx < p.plist.dcpl.filters.size(); ++idx) {
        const auto &fs = p.plist.dcpl.filters.filters[idx];
        if (fs.id != fid) continue;
        outs[0] = Value::scalar(keel::as<keel::f64>(fs.flags), mr);
        if (nargout >= 2u && outs.size() >= 2u) {
            Value cd = Value::matrix(1u, fs.cd_values.size(), ValueType::DOUBLE, mr);
            keel::f64 *dst = cd.dataMut<keel::f64>();
            for (keel::usize i = 0; i < fs.cd_values.size(); ++i) dst[i] = keel::as<keel::f64>(fs.cd_values[i]);
            outs[1] = keel::move(cd);
        }
        if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::fromString(fs.name.as_ref(), mr);
        if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(3.0, mr);
        return;
    }
    throwH5Error("H5P.get_filter_by_id", "filter not found in pipeline", "filterNotFound");
}

void h5p_set_fill_value(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5P.set_fill_value");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fill_value", H5IdKind::PropList);
    bool isDef = false;
    keel::hdf5::Datatype dt = resolveDatatypeArg(args[1], mr, "H5P.set_fill_value", &isDef);
    if (isDef) dt = valueTypeToHdf5Datatype(args[2]);

    if (dt.is_vlen_string()) {
        const keel::String fv = requireScalarText(args[2], "H5P.set_fill_value", "value");
        p.plist.dcpl.set_fill_value_string(fv.as_ref());
        return;
    }
    if (dt.is_fixed_string()) {
        const keel::String fv = requireScalarText(args[2], "H5P.set_fill_value", "value");
        keel::Array<keel::u8> raw(mr);
        raw.resize(dt.byte_size, (dt.str.pad == keel::hdf5::StringPad::SpacePad) ? keel::u8{' '} : keel::u8{0u});
        const keel::usize n = keel::min(fv.size(), keel::as<keel::usize>(dt.byte_size));
        if (n > 0u) keel::mem_copy(raw.data(), fv.data(), n);
        p.plist.dcpl.set_fill_value_bytes(raw.as_ref());
        return;
    }

    const keel::f64 v = args[2].toScalar();
    keel::Array<keel::u8> raw(mr);
    raw.resize(dt.byte_size, 0u);
    auto cerr = keel::hdf5::convert_elements(
        keel::hdf5::Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8 *>(&v), 8u), dt,
        raw.as_mut_ref(), 1u);
    if (cerr.is_err()) throwFromKeelError("H5P.set_fill_value", cerr);
    p.plist.dcpl.set_fill_value_bytes(raw.as_ref());
}

void h5p_get_fill_value(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.get_fill_value");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_fill_value", H5IdKind::PropList);
    bool isDef = false;
    keel::hdf5::Datatype dt = resolveDatatypeArg(args[1], mr, "H5P.get_fill_value", &isDef);
    if (isDef) dt = keel::hdf5::Datatype::float64();

    if (dt.is_vlen_string()) {
        const keel::StringRef sr = p.plist.dcpl.has_string_fill_value ? p.plist.dcpl.string_fill_value.as_ref()
                                                                      : keel::StringRef{};
        Value c = numkit::cells::create(1u, 1u, mr);
        numkit::cells::atMut(c, 0) = Value::fromString(sr, mr);
        outs[0] = keel::move(c);
        return;
    }

    keel::Array<keel::u8> raw(mr);
    if (p.plist.dcpl.has_explicit_fill_value && !p.plist.dcpl.fill_value.empty()) {
        raw = p.plist.dcpl.fill_value.clone(mr);
    } else {
        raw.resize(dt.byte_size, 0u);
    }
    const keel::usize oneDims[2] = {1u, 1u};
    outs[0] = decodeMemoryElementsToValue(dt, raw.as_ref(), keel::ArrayRef<const keel::usize>(oneDims, 2u), nullptr,
                                          nullptr, nullptr, true, mr, "H5P.get_fill_value");
}

void h5p_fill_value_defined(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.fill_value_defined");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.fill_value_defined", H5IdKind::PropList);
    outs[0] = Value::scalar(p.plist.dcpl.has_explicit_fill_value ? 2.0 : 1.0, ctx.engine->allocator());
}

void h5p_set_fill_time(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_fill_time");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fill_time", H5IdKind::PropList);
    p.plist.dcpl.fill_time =
        keel::from_underlying<keel::hdf5::FillTime>(keel::as<keel::u8>(resolveConstOrInt(args[1], "H5P.set_fill_time")));
}

void h5p_get_fill_time(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_fill_time");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_fill_time", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.dcpl.fill_time)), ctx.engine->allocator());
}

void h5p_set_alloc_time(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_alloc_time");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_alloc_time", H5IdKind::PropList);
    p.plist.dcpl.alloc_time = keel::from_underlying<keel::hdf5::AllocTime>(
        keel::as<keel::u8>(resolveConstOrInt(args[1], "H5P.set_alloc_time")));
}

void h5p_get_alloc_time(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_alloc_time");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_alloc_time", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.dcpl.alloc_time)), ctx.engine->allocator());
}

void h5p_set_external(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 4u, 4u, "H5P.set_external");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_external", H5IdKind::PropList);
    keel::hdf5::ExternalSegment seg(mr);
    seg.file_name = requireScalarText(args[1], "H5P.set_external", "name").clone(mr);
    seg.offset = keel::as<keel::u64>(args[2].toScalar());
    const keel::i64 sz = resolveConstOrInt(args[3], "H5P.set_external");
    seg.byte_size = (sz < 0) ? keel::hdf5::kUnlimitedDim : keel::as<keel::u64>(sz);
    p.plist.dcpl.external_segments.push_back(keel::move(seg));
}

void h5p_get_external_count(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_external_count");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_external_count", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.dcpl.external_segments.size()), ctx.engine->allocator());
}

void h5p_get_external(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.get_external");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_external", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.external_segments.size()) throwH5Error("H5P.get_external", "external index out of range");
    const auto &seg = p.plist.dcpl.external_segments[idx];
    outs[0] = Value::fromString(seg.file_name.as_ref(), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(seg.offset), mr);
    if (nargout >= 3u && outs.size() >= 3u) {
        outs[2] = Value::scalar(
            (seg.byte_size == keel::hdf5::kUnlimitedDim) ? -1.0 : keel::as<keel::f64>(seg.byte_size), mr);
    }
}

void h5p_set_virtual(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 5u, 5u, "H5P.set_virtual");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &dcpl = requireValidH5Id(args[0], "H5P.set_virtual", H5IdKind::PropList);
    const H5IdPayload &vspace = requireValidH5Id(args[1], "H5P.set_virtual", H5IdKind::Dataspace);
    const keel::String srcFile = requireScalarText(args[2], "H5P.set_virtual", "src_file_name");
    const keel::String srcDset = requireScalarText(args[3], "H5P.set_virtual", "src_dset_name");
    const H5IdPayload &srcSpace = requireValidH5Id(args[4], "H5P.set_virtual", H5IdKind::Dataspace);

    dcpl.plist.dcpl.layout = keel::hdf5::LayoutClass::Virtual;
    keel::hdf5::VirtualMapping vm(mr);
    vm.vspace = vspace.dataspace.clone(mr);
    vm.src_file_name = srcFile.clone(mr);
    vm.src_dset_name = srcDset.clone(mr);
    vm.src_space = srcSpace.dataspace.clone(mr);
    dcpl.plist.dcpl.virtual_mappings.push_back(keel::move(vm));
}

void h5p_get_virtual_count(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_virtual_count");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_count", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.dcpl.virtual_mappings.size()), ctx.engine->allocator());
}

void h5p_get_virtual_filename(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.get_virtual_filename");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_filename", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.virtual_mappings.size()) throwH5Error("H5P.get_virtual_filename", "mapping index out of range");
    outs[0] = Value::fromString(p.plist.dcpl.virtual_mappings[idx].src_file_name.as_ref(), mr);
}

void h5p_get_virtual_dsetname(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.get_virtual_dsetname");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_dsetname", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.virtual_mappings.size()) throwH5Error("H5P.get_virtual_dsetname", "mapping index out of range");
    outs[0] = Value::fromString(p.plist.dcpl.virtual_mappings[idx].src_dset_name.as_ref(), mr);
}

void h5p_get_virtual_vspace(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.get_virtual_vspace");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_vspace", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.virtual_mappings.size()) throwH5Error("H5P.get_virtual_vspace", "mapping index out of range");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = p.plist.dcpl.virtual_mappings[idx].vspace.clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5p_get_virtual_srcspace(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.get_virtual_srcspace");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_srcspace", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.virtual_mappings.size()) throwH5Error("H5P.get_virtual_srcspace", "mapping index out of range");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = p.plist.dcpl.virtual_mappings[idx].src_space.clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5p_set_virtual_view(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_virtual_view");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_virtual_view", H5IdKind::PropList);
    p.plist.virtualView = resolveConstOrInt(args[1], "H5P.set_virtual_view");
}

void h5p_get_virtual_view(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_virtual_view");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_view", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.virtualView), ctx.engine->allocator());
}

void h5p_set_virtual_printf_gap(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5P.set_virtual_printf_gap");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_virtual_printf_gap", H5IdKind::PropList);
    p.plist.virtualPrintfGap = keel::as<keel::u64>(args[1].toScalar());
}

void h5p_get_virtual_printf_gap(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5P.get_virtual_printf_gap");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_printf_gap", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.virtualPrintfGap), ctx.engine->allocator());
}

constexpr BuiltinEntry kH5PlistDcplEntries[] = {
    {"H5P.set_chunk",              &h5p_set_chunk},
    {"H5P.get_chunk",              &h5p_get_chunk},
    {"H5P.set_chunk_opts",         &h5p_set_chunk_opts},
    {"H5P.get_chunk_opts",         &h5p_get_chunk_opts},
    {"H5P.set_layout",             &h5p_set_layout},
    {"H5P.get_layout",             &h5p_get_layout},
    {"H5P.set_deflate",            &h5p_set_deflate},
    {"H5P.set_shuffle",            &h5p_set_shuffle},
    {"H5P.set_fletcher32",        &h5p_set_fletcher32},
    {"H5P.set_nbit",               &h5p_set_nbit},
    {"H5P.set_scaleoffset",        &h5p_set_scaleoffset},
    {"H5P.set_szip",               &h5p_set_szip},
    {"H5P.set_filter",             &h5p_set_filter},
    {"H5P.modify_filter",          &h5p_modify_filter},
    {"H5P.remove_filter",          &h5p_remove_filter},
    {"H5P.all_filters_avail",      &h5p_all_filters_avail},
    {"H5P.get_nfilters",           &h5p_get_nfilters},
    {"H5P.get_filter",             &h5p_get_filter},
    {"H5P.get_filter_by_id",       &h5p_get_filter_by_id},
    {"H5P.set_fill_value",         &h5p_set_fill_value},
    {"H5P.get_fill_value",         &h5p_get_fill_value},
    {"H5P.fill_value_defined",     &h5p_fill_value_defined},
    {"H5P.set_fill_time",          &h5p_set_fill_time},
    {"H5P.get_fill_time",          &h5p_get_fill_time},
    {"H5P.set_alloc_time",         &h5p_set_alloc_time},
    {"H5P.get_alloc_time",         &h5p_get_alloc_time},
    {"H5P.set_external",           &h5p_set_external},
    {"H5P.get_external_count",     &h5p_get_external_count},
    {"H5P.get_external",           &h5p_get_external},
    {"H5P.set_virtual",            &h5p_set_virtual},
    {"H5P.get_virtual_count",      &h5p_get_virtual_count},
    {"H5P.get_virtual_filename",   &h5p_get_virtual_filename},
    {"H5P.get_virtual_dsetname",   &h5p_get_virtual_dsetname},
    {"H5P.get_virtual_vspace",     &h5p_get_virtual_vspace},
    {"H5P.get_virtual_srcspace",   &h5p_get_virtual_srcspace},
    {"H5P.set_virtual_view",       &h5p_set_virtual_view},
    {"H5P.get_virtual_view",       &h5p_get_virtual_view},
    {"H5P.set_virtual_printf_gap", &h5p_set_virtual_printf_gap},
    {"H5P.get_virtual_printf_gap", &h5p_get_virtual_printf_gap},
};

} // namespace

void registerHdf5LowPlistDcpl(PluginContext &ctx)
{
    ctx.registerFunctions(
        keel::ArrayRef<BuiltinEntry>(kH5PlistDcplEntries, sizeof(kH5PlistDcplEntries) / sizeof(kH5PlistDcplEntries[0])));
}

} // namespace numkit::hdf5::low
