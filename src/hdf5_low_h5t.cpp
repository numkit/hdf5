// src/hdf5_low_h5t.cpp
//
// Low-level HDF5 packages (`H5T` Datatypes — 59/59 methods).

#include "hdf5_low_helpers.hpp"

namespace numkit::hdf5::low {

namespace {

void h5t_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.create");
    auto *mr = ctx.engine->allocator();
    const keel::i64 cls = resolveConstOrInt(args[0], "H5T.create");
    const keel::i64 sz = resolveConstOrInt(args[1], "H5T.create");

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    if (cls == 6) {
        if (sz <= 0) throwH5Error("H5T.create", "compound byte size must be positive");
        hp->datatype = keel::hdf5::Datatype::compound_empty(keel::as<keel::u32>(sz), mr);
    } else if (cls == 5) {
        if (sz <= 0) throwH5Error("H5T.create", "opaque byte size must be positive");
        hp->datatype = keel::hdf5::Datatype::opaque(keel::as<keel::u32>(sz), {}, mr);
    } else if (cls == 8) {
        const keel::u32 bsz = (sz <= 1) ? 1u : ((sz <= 2) ? 2u : ((sz <= 4) ? 4u : 8u));
        keel::hdf5::Datatype base = (bsz == 1u) ? keel::hdf5::Datatype::int8(mr)
                                                : ((bsz == 2u) ? keel::hdf5::Datatype::int16(keel::hdf5::native_endian(), mr)
                                                               : ((bsz == 4u) ? keel::hdf5::Datatype::int32(keel::hdf5::native_endian(), mr)
                                                                              : keel::hdf5::Datatype::int64(keel::hdf5::native_endian(), mr)));
        hp->datatype = keel::hdf5::Datatype::enum_empty(keel::move(base), mr);
    } else if (cls == 3) {
        if (sz == kH5T_VARIABLE) {
            hp->datatype = keel::hdf5::Datatype::vlen_string(keel::hdf5::CharEncoding::Ascii,
                                                             keel::hdf5::StringPad::NullTerm, mr);
        } else {
            if (sz <= 0) throwH5Error("H5T.create", "string byte size must be positive or H5T_VARIABLE");
            hp->datatype = keel::hdf5::Datatype::fixed_string(keel::as<keel::u32>(sz), keel::hdf5::CharEncoding::Ascii,
                                                              keel::hdf5::StringPad::NullTerm, mr);
        }
    } else {
        throwH5Error("H5T.create", "H5T.create supports H5T_COMPOUND, H5T_OPAQUE, H5T_ENUM, or H5T_STRING");
    }
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.copy");
    auto *mr = ctx.engine->allocator();
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    if (const H5IdPayload *dsetP = tryGetH5Id(args[0]); dsetP && dsetP->isValid() && dsetP->kind == H5IdKind::Dataset) {
        auto dt = dsetP->dataset.datatype(mr);
        if (!dt.is_ok()) throwFromKeelError("H5T.copy", dt.error());
        hp->datatype = keel::move(dt.value());
    } else {
        if (const H5IdPayload *srcTp = tryGetH5Id(args[0]); srcTp && srcTp->isValid() && srcTp->kind == H5IdKind::Datatype) {
            hp->lsbPad = srcTp->lsbPad;
            hp->msbPad = srcTp->msbPad;
            hp->inPad = srcTp->inPad;
            hp->mantNorm = srcTp->mantNorm;
        }
        hp->datatype = resolveDatatypeArg(args[0], mr, "H5T.copy");
    }
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.close");
    requireValidH5Id(args[0], "H5T.close", H5IdKind::Datatype).closeNow();
}

void h5t_equal(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.equal");
    auto *mr = ctx.engine->allocator();
    const auto a = resolveDatatypeArg(args[0], mr, "H5T.equal");
    const auto b = resolveDatatypeArg(args[1], mr, "H5T.equal");
    outs[0] = Value::scalar(a.equals(b) ? 1.0 : 0.0, mr);
}

void h5t_lock(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.lock");
    requireValidH5Id(args[0], "H5T.lock", H5IdKind::Datatype).typeLocked = true;
}

void h5t_commit(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    if (args.size() != 3u && args.size() != 6u) {
        throwH5Error("H5T.commit", "expected 3 or 6 arguments");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5T.commit", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5T.commit", /*followLeafMount=*/false, mr);
    H5IdPayload &tp = requireValidH5Id(args[2], "H5T.commit", H5IdKind::Datatype);

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() == 6u) {
        if (const auto *lp = resolveOptionalPlist(args[3], PListKind::LinkCreate, "H5T.commit")) lcpl = lp->lcpl;
    }
    auto cRes = tgt.baseGroup.commit_datatype(tgt.relPath.as_ref(), tp.datatype, lcpl);
    if (!cRes.is_ok()) throwFromKeelError("H5T.commit", cRes.error(), name.as_ref());
    if (tp.fileBox) tp.fileBox->unregisterHandle(&tp);
    tp.fileBox = keel::move(tgt.fileBox);
    if (tp.fileBox) tp.fileBox->registerHandle(&tp);
    tp.objPath = keel::move(tgt.fullLogicalPath);
    tp.committedType = keel::move(cRes.value());
    tp.isCommittedType = true;
    tp.typeLocked = true;
}

void h5t_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5T.open");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5T.open", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5T.open", /*followLeafMount=*/false, mr);

    auto cRes = tgt.baseGroup.open_datatype(tgt.relPath.as_ref());
    if (!cRes.is_ok()) throwFromKeelError("H5T.open", cRes.error(), name.as_ref());
    auto dtRes = cRes->datatype(mr);
    if (!dtRes.is_ok()) throwFromKeelError("H5T.open", dtRes.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->isCommittedType = true;
    hp->typeLocked = true;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->committedType = keel::move(cRes.value());
    hp->datatype = keel::move(dtRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_committed(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.committed");
    const H5IdPayload *p = tryGetH5Id(args[0]);
    outs[0] = Value::scalar((p && p->isValid() && p->kind == H5IdKind::Datatype && p->isCommittedType) ? 1.0 : 0.0,
                            ctx.engine->allocator());
}

void h5t_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.flush");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.flush", H5IdKind::Datatype);
    if (p.fileBox && p.fileBox->file.is_open()) {
        auto err = p.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5T.flush", err);
    }
}

void h5t_refresh(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.refresh");
    keel::discard(requireValidH5Id(args[0], "H5T.refresh", H5IdKind::Datatype));
}

void h5t_get_create_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_create_plist");
    auto *mr = ctx.engine->allocator();
    keel::discard(requireValidH5Id(args[0], "H5T.get_create_plist", H5IdKind::Datatype));
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::DatatypeCreate;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

bool datatypeContainsClass(const keel::hdf5::Datatype &dt, keel::i64 targetCls) noexcept
{
    const keel::i64 myCls = dt.is_vlen_string() ? 3 : keel::as<keel::i64>(keel::to_underlying(dt.kind));
    if (myCls == targetCls) return true;
    if (dt.base_type && !dt.is_vlen_string() && datatypeContainsClass(*dt.base_type, targetCls)) return true;
    for (keel::usize i = 0; i < dt.members.size(); ++i) {
        if (dt.members[i].type && datatypeContainsClass(*dt.members[i].type, targetCls)) return true;
    }
    return false;
}

void h5t_detect_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.detect_class");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.detect_class");
    const keel::i64 cls = resolveConstOrInt(args[1], "H5T.detect_class");
    outs[0] = Value::logicalScalar(datatypeContainsClass(dt, cls), mr);
}

void h5t_get_native_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 2u, "H5T.get_native_type");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_native_type");
    if (args.size() == 2u) keel::discard(resolveConstOrInt(args[1], "H5T.get_native_type"));
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = toNativeDatatype(dt, mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_get_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_class");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_class");
    if (dt.is_vlen_string()) {
        outs[0] = Value::scalar(3.0, mr);
        return;
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(dt.kind)), mr);
}

void h5t_get_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_size");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_size");
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.is_vlen_string() ? 8u : dt.byte_size), mr);
}

void h5t_set_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_size");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_size", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_size", "datatype is locked/immutable");
    const keel::i64 sz = resolveConstOrInt(args[1], "H5T.set_size");
    if (p.datatype.kind == keel::hdf5::TypeClass::String || p.datatype.is_vlen_string()) {
        const auto enc = p.datatype.str.encoding;
        const auto pad = p.datatype.str.pad;
        if (sz == kH5T_VARIABLE) {
            p.datatype = keel::hdf5::Datatype::vlen_string(enc, pad, mr);
        } else {
            if (sz <= 0) throwH5Error("H5T.set_size", "size must be positive or H5T_VARIABLE");
            p.datatype = keel::hdf5::Datatype::fixed_string(keel::as<keel::u32>(sz), enc, pad, mr);
        }
        return;
    }
    if (sz <= 0) throwH5Error("H5T.set_size", "size must be positive");
    p.datatype.byte_size = keel::as<keel::u32>(sz);
    if (p.datatype.kind == keel::hdf5::TypeClass::FixedPoint) {
        const keel::u16 maxBits = keel::as<keel::u16>(p.datatype.byte_size * 8u);
        if (p.datatype.fixed.bit_precision > maxBits) p.datatype.fixed.bit_precision = maxBits;
    }
}

void h5t_set_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_order");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_order", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_order", "datatype is locked");
    const auto ord = keel::from_underlying<keel::hdf5::Endian>(
        keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_order")));
    p.datatype.fixed.endian = ord;
    p.datatype.flt.endian = ord;
}

void h5t_get_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_order");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_order");
    const auto ord = (dt.kind == keel::hdf5::TypeClass::FloatingPoint) ? dt.flt.endian : dt.fixed.endian;
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(ord)), mr);
}

void h5t_set_sign(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_sign");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_sign", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_sign", "datatype is locked");
    p.datatype.fixed.is_signed = (resolveConstOrInt(args[1], "H5T.set_sign") != 0);
}

void h5t_get_sign(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_sign");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_sign");
    outs[0] = Value::scalar(dt.fixed.is_signed ? 1.0 : 0.0, mr);
}

void h5t_set_precision(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_precision");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_precision", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_precision", "datatype is locked");
    const keel::u16 prec = keel::as<keel::u16>(args[1].toScalar());
    p.datatype.fixed.bit_precision = prec;
    p.datatype.flt.bit_precision = prec;
}

void h5t_get_precision(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_precision");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_precision");
    const keel::u16 prec = (dt.kind == keel::hdf5::TypeClass::FloatingPoint) ? dt.flt.bit_precision : dt.fixed.bit_precision;
    outs[0] = Value::scalar(keel::as<keel::f64>(prec), mr);
}

void h5t_set_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_offset");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_offset", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_offset", "datatype is locked");
    const keel::u16 off = keel::as<keel::u16>(args[1].toScalar());
    p.datatype.fixed.bit_offset = off;
    p.datatype.flt.bit_offset = off;
}

void h5t_get_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_offset");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_offset");
    const keel::u16 off = (dt.kind == keel::hdf5::TypeClass::FloatingPoint) ? dt.flt.bit_offset : dt.fixed.bit_offset;
    outs[0] = Value::scalar(keel::as<keel::f64>(off), mr);
}

void h5t_set_pad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5T.set_pad");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_pad", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_pad", "datatype is locked");
    p.lsbPad = keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_pad"));
    p.msbPad = keel::as<keel::u8>(resolveConstOrInt(args[2], "H5T.set_pad"));
    p.datatype.fixed.lo_pad = (p.lsbPad != 0u);
    p.datatype.fixed.hi_pad = (p.msbPad != 0u);
}

void h5t_get_pad(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_pad");
    auto *mr = ctx.engine->allocator();
    if (const H5IdPayload *p = tryGetH5Id(args[0]); p && p->isValid() && p->kind == H5IdKind::Datatype) {
        outs[0] = Value::scalar(keel::as<keel::f64>(p->lsbPad), mr);
        if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(p->msbPad), mr);
        return;
    }
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_pad");
    outs[0] = Value::scalar(dt.fixed.lo_pad ? 1.0 : 0.0, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(dt.fixed.hi_pad ? 1.0 : 0.0, mr);
}

void h5t_set_fields(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 6u, 6u, "H5T.set_fields");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_fields", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_fields", "datatype is locked");
    p.datatype.flt.sign_location = keel::as<keel::u8>(args[1].toScalar());
    p.datatype.flt.exp_location  = keel::as<keel::u8>(args[2].toScalar());
    p.datatype.flt.exp_size      = keel::as<keel::u8>(args[3].toScalar());
    p.datatype.flt.mant_location = keel::as<keel::u8>(args[4].toScalar());
    p.datatype.flt.mant_size     = keel::as<keel::u8>(args[5].toScalar());
}

void h5t_get_fields(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_fields");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_fields");
    if (dt.kind != keel::hdf5::TypeClass::FloatingPoint) {
        throwH5Error("H5T.get_fields", "datatype is not floating-point");
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.flt.sign_location), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(dt.flt.exp_location), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(dt.flt.exp_size), mr);
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(keel::as<keel::f64>(dt.flt.mant_location), mr);
    if (nargout >= 5u && outs.size() >= 5u) outs[4] = Value::scalar(keel::as<keel::f64>(dt.flt.mant_size), mr);
}

void h5t_set_ebias(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_ebias");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_ebias", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_ebias", "datatype is locked");
    p.datatype.flt.exp_bias = keel::as<keel::u32>(args[1].toScalar());
}

void h5t_get_ebias(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_ebias");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_ebias");
    if (dt.kind != keel::hdf5::TypeClass::FloatingPoint) {
        throwH5Error("H5T.get_ebias", "datatype is not floating-point");
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.flt.exp_bias), mr);
}

void h5t_set_norm(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_norm");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_norm", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_norm", "datatype is locked");
    p.mantNorm = keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_norm"));
}

void h5t_get_norm(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_norm");
    auto *mr = ctx.engine->allocator();
    if (const H5IdPayload *p = tryGetH5Id(args[0]); p && p->isValid() && p->kind == H5IdKind::Datatype) {
        outs[0] = Value::scalar(keel::as<keel::f64>(p->mantNorm), mr);
        return;
    }
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_norm");
    if (dt.kind != keel::hdf5::TypeClass::FloatingPoint) {
        throwH5Error("H5T.get_norm", "datatype is not floating-point");
    }
    outs[0] = Value::scalar(0.0, mr);
}

void h5t_set_inpad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_inpad");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_inpad", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_inpad", "datatype is locked");
    p.inPad = keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_inpad"));
}

void h5t_get_inpad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_inpad");
    auto *mr = ctx.engine->allocator();
    if (const H5IdPayload *p = tryGetH5Id(args[0]); p && p->isValid() && p->kind == H5IdKind::Datatype) {
        outs[0] = Value::scalar(keel::as<keel::f64>(p->inPad), mr);
        return;
    }
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_inpad");
    if (dt.kind != keel::hdf5::TypeClass::FloatingPoint) {
        throwH5Error("H5T.get_inpad", "datatype is not floating-point");
    }
    outs[0] = Value::scalar(0.0, mr);
}

void h5t_set_strpad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_strpad");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_strpad", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_strpad", "datatype is locked");
    p.datatype.str.pad = keel::from_underlying<keel::hdf5::StringPad>(
        keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_strpad")));
}

void h5t_get_strpad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_strpad");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_strpad");
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(dt.str.pad)), mr);
}

void h5t_set_cset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_cset");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_cset", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_cset", "datatype is locked");
    p.datatype.str.encoding = (resolveConstOrInt(args[1], "H5T.set_cset") == 1)
                                  ? keel::hdf5::CharEncoding::Utf8
                                  : keel::hdf5::CharEncoding::Ascii;
}

void h5t_get_cset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_cset");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_cset");
    outs[0] = Value::scalar((dt.str.encoding == keel::hdf5::CharEncoding::Utf8) ? 1.0 : 0.0, mr);
}

void h5t_is_variable_str(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.is_variable_str");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.is_variable_str");
    outs[0] = Value::scalar(dt.is_vlen_string() ? 1.0 : 0.0, mr);
}

void h5t_set_tag(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5T.set_tag");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_tag", H5IdKind::Datatype);
    p.datatype.opaque_tag = requireScalarText(args[1], "H5T.set_tag", "tag").clone(ctx.engine->allocator());
}

void h5t_get_tag(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_tag");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_tag");
    outs[0] = Value::fromString(dt.opaque_tag.as_ref(), mr);
}

void h5t_get_super(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5T.get_super");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_super");
    if (!dt.base_type) throwH5Error("H5T.get_super", "datatype has no base super-type");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = dt.base_type->clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

constexpr BuiltinEntry kH5tEntries[] = {
    {"H5T.create",           &h5t_create},
    {"H5T.copy",             &h5t_copy},
    {"H5T.close",            &h5t_close},
    {"H5T.equal",            &h5t_equal},
    {"H5T.lock",             &h5t_lock},
    {"H5T.commit",           &h5t_commit},
    {"H5T.open",             &h5t_open},
    {"H5T.committed",        &h5t_committed},
    {"H5T.flush",            &h5t_flush},
    {"H5T.refresh",          &h5t_refresh},
    {"H5T.get_create_plist", &h5t_get_create_plist},
    {"H5T.detect_class",     &h5t_detect_class},
    {"H5T.get_native_type",  &h5t_get_native_type},
    {"H5T.get_class",        &h5t_get_class},
    {"H5T.get_size",         &h5t_get_size},
    {"H5T.set_size",         &h5t_set_size},
    {"H5T.set_order",        &h5t_set_order},
    {"H5T.get_order",        &h5t_get_order},
    {"H5T.set_sign",         &h5t_set_sign},
    {"H5T.get_sign",         &h5t_get_sign},
    {"H5T.set_precision",    &h5t_set_precision},
    {"H5T.get_precision",    &h5t_get_precision},
    {"H5T.set_offset",       &h5t_set_offset},
    {"H5T.get_offset",       &h5t_get_offset},
    {"H5T.set_pad",          &h5t_set_pad},
    {"H5T.get_pad",          &h5t_get_pad},
    {"H5T.set_fields",       &h5t_set_fields},
    {"H5T.get_fields",       &h5t_get_fields},
    {"H5T.set_ebias",        &h5t_set_ebias},
    {"H5T.get_ebias",        &h5t_get_ebias},
    {"H5T.set_norm",         &h5t_set_norm},
    {"H5T.get_norm",         &h5t_get_norm},
    {"H5T.set_inpad",        &h5t_set_inpad},
    {"H5T.get_inpad",        &h5t_get_inpad},
    {"H5T.set_strpad",       &h5t_set_strpad},
    {"H5T.get_strpad",       &h5t_get_strpad},
    {"H5T.set_cset",         &h5t_set_cset},
    {"H5T.get_cset",         &h5t_get_cset},
    {"H5T.is_variable_str",  &h5t_is_variable_str},
    {"H5T.set_tag",          &h5t_set_tag},
    {"H5T.get_tag",          &h5t_get_tag},
    {"H5T.get_super",        &h5t_get_super},
};

} // namespace

void registerHdf5LowH5t(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5tEntries, sizeof(kH5tEntries) / sizeof(kH5tEntries[0])));
}

} // namespace numkit::hdf5::low
