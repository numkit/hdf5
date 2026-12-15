// src/hdf5_low_h5d.cpp
//
// Low-level HDF5 `H5D` Dataset operations (18/18) and `encodeValueForWrite`.

#include "hdf5_low_helpers.hpp"
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <keel/array.h>

namespace numkit::hdf5::low {

void encodeValueForWrite(const Value &data, const keel::hdf5::Datatype &targetDt, keel::usize numel,
                         keel::Array<keel::u8> &outRaw, keel::Allocator *mr, keel::StringRef fnName)
{
    using namespace keel::hdf5;
    if (targetDt.kind == TypeClass::Compound) {
        if (!data.isStruct() || data.numel() != 1u) {
            throwH5Error(fnName, "compound dataset write requires a scalar struct of field arrays",
                         "badCompoundData");
        }
        const keel::usize stride = targetDt.byte_size;
        outRaw.resize(numel * stride, 0u);
        for (keel::usize m = 0; m < targetDt.members.size(); ++m) {
            const CompoundMember &cm = targetDt.members[m];
            if (!cm.type || !numkit::structs::hasField(data, cm.name.as_ref())) continue;
            keel::Array<keel::u8> fRaw(mr);
            encodeValueForWrite(numkit::structs::field(data, cm.name.as_ref()), *cm.type, numel, fRaw, mr, fnName);
            const keel::usize fSz = cm.type->byte_size;
            for (keel::usize i = 0; i < numel && (i + 1u) * fSz <= fRaw.size(); ++i) {
                keel::mem_copy(outRaw.data() + i * stride + cm.byte_offset, fRaw.data() + i * fSz, fSz);
            }
        }
        return;
    }

    if (targetDt.is_fixed_string()) {
        const keel::usize stride = targetDt.byte_size;
        const keel::u8 padB = (targetDt.str.pad == StringPad::SpacePad) ? keel::as<keel::u8>(' ') : 0u;
        outRaw.resize(numel * stride, padB);
        if (data.type() == ValueType::CHAR && numel == 1u) {
            const keel::String s = data.toString(mr);
            const keel::usize n = (s.size() < stride) ? s.size() : stride;
            if (n > 0u) keel::mem_copy(outRaw.data(), s.data(), n);
            if (targetDt.str.pad == StringPad::NullTerm && stride > 0u && s.size() >= stride) outRaw[stride - 1u] = 0u;
            return;
        }
        for (keel::usize i = 0; i < numel && i < data.numel(); ++i) {
            keel::String s(mr);
            if (data.type() == ValueType::STRING) s = numkit::strings::elem(data, i, mr);
            else if (data.isCell()) s = requireScalarText(numkit::cells::at(data, i), fnName, "cell string");
            else break;
            const keel::usize n = (s.size() < stride) ? s.size() : stride;
            if (n > 0u) keel::mem_copy(outRaw.data() + i * stride, s.data(), n);
            if (targetDt.str.pad == StringPad::NullTerm && stride > 0u && s.size() >= stride) {
                outRaw[i * stride + stride - 1u] = 0u;
            }
        }
        return;
    }

    if (targetDt.kind == TypeClass::Reference) {
        const keel::ByteRef refBytes = data.byteView();
        if (!data.isNumeric() || refBytes.size() < numel * targetDt.byte_size) {
            throwH5Error(fnName, "reference data must be a uint8 buffer of raw reference bytes", "badRefData");
        }
        outRaw.resize(numel * targetDt.byte_size);
        if (!outRaw.empty()) {
            keel::mem_copy(outRaw.data(), refBytes.data(), outRaw.size());
        }
        return;
    }

    if (data.isNumeric() || data.isLogical()) {
        outRaw.resize(numel * targetDt.byte_size, 0u);
        if (numel == 0u) return;
        if (data.isScalar() && data.type() == ValueType::DOUBLE && !data.isSparse()) {
            const keel::f64 sv = data.toScalar();
            auto err = convert_elements(Datatype::float64(),
                                        keel::ByteRef(reinterpret_cast<const keel::u8 *>(&sv), 8u), targetDt,
                                        outRaw.as_mut_ref(), 1u);
            if (err.is_err()) throwFromKeelError(fnName, err);
            return;
        }
        if (data.isScalar() && data.isLogical() && !data.isSparse()) {
            const keel::u8 bv = data.toBool() ? 1u : 0u;
            auto err = convert_elements(Datatype::uint8(), keel::ByteRef(&bv, 1u), targetDt, outRaw.as_mut_ref(), 1u);
            if (err.is_err()) throwFromKeelError(fnName, err);
            return;
        }
        const Datatype srcDt = valueTypeToHdf5Datatype(data);
        auto err = convert_elements(srcDt, data.byteView(),
                                    targetDt, outRaw.as_mut_ref(), numel);
        if (err.is_err()) throwFromKeelError(fnName, err);
        return;
    }

    throwH5Error(fnName, "unsupported value type for HDF5 write");
}

namespace {

void h5d_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 5u && args.size() != 7u) {
        throwH5Error("H5D.create", "expected 5 or 7 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5D.create", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5D.create", /*followLeafMount=*/false, mr);
    const auto dtype = resolveDatatypeArg(args[2], mr, "H5D.create");
    const H5IdPayload &spPayload = requireValidH5Id(args[3], "H5D.create", H5IdKind::Dataspace);

    keel::hdf5::LinkCreateProps lcpl{};
    keel::hdf5::DatasetCreateProps dcpl(mr);
    keel::hdf5::DatasetAccessProps dapl(mr);

    if (args.size() == 5u) {
        if (const auto *dp = resolveOptionalPlist(args[4], PListKind::DatasetCreate, "H5D.create")) {
            dcpl = dp->dcpl.clone(mr);
        }
    } else {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5D.create")) lcpl = lp->lcpl;
        if (const auto *dp = resolveOptionalPlist(args[5], PListKind::DatasetCreate, "H5D.create")) {
            dcpl = dp->dcpl.clone(mr);
        }
        if (const auto *ap = resolveOptionalPlist(args[6], PListKind::DatasetAccess, "H5D.create")) {
            dapl = ap->dapl.clone(mr);
        }
    }

    auto dRes = tgt.baseGroup.create_dataset(tgt.relPath.as_ref(), dtype, spPayload.dataspace, lcpl, dcpl, dapl);
    if (!dRes.is_ok()) throwFromKeelError("H5D.create", dRes.error(), name.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataset;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->dataset = keel::move(dRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5D.open");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5D.open", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5D.open", /*followLeafMount=*/false, mr);

    keel::hdf5::DatasetAccessProps dapl(mr);
    if (args.size() >= 3u) {
        if (const auto *ap = resolveOptionalPlist(args[2], PListKind::DatasetAccess, "H5D.open")) {
            dapl = ap->dapl.clone(mr);
        }
    }

    auto dRes = tgt.baseGroup.open_dataset(tgt.relPath.as_ref(), dapl);
    if (!dRes.is_ok()) throwFromKeelError("H5D.open", dRes.error(), name.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataset;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->dataset = keel::move(dRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.close");
    requireValidH5Id(args[0], "H5D.close", H5IdKind::Dataset).closeNow();
}

void h5d_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.flush");
    H5IdPayload &d = requireValidH5Id(args[0], "H5D.flush", H5IdKind::Dataset);
    if (d.fileBox && d.fileBox->file.is_open()) {
        auto err = d.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5D.flush", err);
    }
}

void h5d_refresh(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.refresh");
    keel::discard(requireValidH5Id(args[0], "H5D.refresh", H5IdKind::Dataset));
}

void h5d_get_space(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.get_space");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_space", H5IdKind::Dataset);
    auto sp = d.dataset.dataspace(mr);
    if (!sp.is_ok()) throwFromKeelError("H5D.get_space", sp.error());
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = keel::move(sp.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_get_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.get_type");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_type", H5IdKind::Dataset);
    auto dt = d.dataset.datatype(mr);
    if (!dt.is_ok()) throwFromKeelError("H5D.get_type", dt.error());
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::move(dt.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_get_create_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.get_create_plist");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_create_plist", H5IdKind::Dataset);
    auto di = d.dataset.info(mr);
    if (!di.is_ok()) throwFromKeelError("H5D.get_create_plist", di.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::DatasetCreate;
    hp->plist.dcpl.layout = di->layout;
    hp->plist.dcpl.chunk_dims = di->chunk_dims.clone(mr);
    hp->plist.dcpl.filters = di->filters.clone(mr);
    hp->plist.dcpl.fill_value = di->fill_value.clone(mr);
    hp->plist.dcpl.has_explicit_fill_value = di->has_fill_value;
    hp->plist.dcpl.fill_time = di->fill_time;
    hp->plist.dcpl.alloc_time = di->alloc_time;
    for (keel::usize i = 0; i < di->external_segments.size(); ++i) {
        hp->plist.dcpl.external_segments.push_back(di->external_segments[i].clone(mr));
    }
    for (keel::usize i = 0; i < di->virtual_mappings.size(); ++i) {
        hp->plist.dcpl.virtual_mappings.push_back(di->virtual_mappings[i].clone(mr));
    }
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_get_access_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.get_access_plist");
    auto *mr = ctx.engine->allocator();
    keel::discard(requireValidH5Id(args[0], "H5D.get_access_plist", H5IdKind::Dataset));
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::DatasetAccess;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_get_storage_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.get_storage_size");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_storage_size", H5IdKind::Dataset);
    auto di = d.dataset.info(mr);
    if (!di.is_ok()) throwFromKeelError("H5D.get_storage_size", di.error());
    outs[0] = Value::scalar(keel::as<keel::f64>(di->allocated_bytes), mr);
}

void h5d_get_space_status(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.get_space_status");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_space_status", H5IdKind::Dataset);
    auto di = d.dataset.info(mr);
    if (!di.is_ok()) throwFromKeelError("H5D.get_space_status", di.error());

    keel::f64 status = 0.0;
    if (di->layout == keel::hdf5::LayoutClass::Compact) {
        status = 2.0;
    } else if (di->layout == keel::hdf5::LayoutClass::Contiguous) {
        status = (di->data_addr != keel::hdf5::kUndefAddr) ? 2.0 : 0.0;
    } else if (di->layout == keel::hdf5::LayoutClass::Chunked) {
        if (di->allocated_bytes > 0u) {
            auto sp = d.dataset.dataspace(mr);
            auto dt = d.dataset.datatype(mr);
            const keel::u64 fullBytes =
                (sp.is_ok() && dt.is_ok()) ? (sp->extent_numel().value_or(0u) * dt->byte_size) : 0u;
            status = (di->filters.empty() && di->allocated_bytes < fullBytes) ? 1.0 : 2.0;
        }
    }
    outs[0] = Value::scalar(status, mr);
}

void h5d_vlen_get_buf_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5D.vlen_get_buf_size");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.vlen_get_buf_size", H5IdKind::Dataset);
    const auto dt = resolveDatatypeArg(args[1], mr, "H5D.vlen_get_buf_size");
    const H5IdPayload &sp = requireValidH5Id(args[2], "H5D.vlen_get_buf_size", H5IdKind::Dataspace);

    keel::usize totalBytes = 0u;
    if (dt.is_vlen_string()) {
        auto strs = d.dataset.read_strings(sp.dataspace, mr);
        if (!strs.is_ok()) throwFromKeelError("H5D.vlen_get_buf_size", strs.error());
        for (keel::usize i = 0; i < strs->size(); ++i) totalBytes += (*strs)[i].size() + 1u;
    } else if (dt.kind == keel::hdf5::TypeClass::VarLen) {
        auto seqs = d.dataset.read_vlen_sequences(sp.dataspace, mr);
        if (!seqs.is_ok()) throwFromKeelError("H5D.vlen_get_buf_size", seqs.error());
        for (keel::usize i = 0; i < seqs->size(); ++i) totalBytes += (*seqs)[i].size();
    } else {
        totalBytes = keel::as<keel::usize>(sp.dataspace.selected_numel().value_or(0u)) * dt.byte_size;
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(totalBytes), mr);
}

void h5d_fill(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 5u, 5u, "H5D.fill");
    auto *mr = ctx.engine->allocator();
    bool isFillDef = false;
    keel::hdf5::Datatype fillDt = resolveDatatypeArg(args[1], mr, "H5D.fill", &isFillDef);
    if (isFillDef) fillDt = valueTypeToHdf5Datatype(args[0]);
    bool isBufDef = false;
    keel::hdf5::Datatype bufDt = resolveDatatypeArg(args[3], mr, "H5D.fill", &isBufDef);
    if (isBufDef) bufDt = valueTypeToHdf5Datatype(args[2]);
    const H5IdPayload &sp = requireValidH5Id(args[4], "H5D.fill", H5IdKind::Dataspace);

    const keel::usize numel = keel::as<keel::usize>(sp.dataspace.extent_numel().value_or(0u));
    keel::Array<keel::u8> bufBytes(mr);
    encodeValueForWrite(args[2], bufDt, numel, bufBytes, mr, "H5D.fill");

    keel::Array<keel::u8> fillBytes(mr);
    if (!args[0].isEmpty()) {
        keel::Array<keel::u8> srcFill(mr);
        encodeValueForWrite(args[0], fillDt, 1u, srcFill, mr, "H5D.fill");
        fillBytes.resize(bufDt.byte_size, 0u);
        auto cerr = keel::hdf5::convert_elements(fillDt, srcFill.as_ref(), bufDt, fillBytes.as_mut_ref(), 1u);
        if (cerr.is_err()) throwFromKeelError("H5D.fill", cerr);
    } else {
        fillBytes.resize(bufDt.byte_size, 0u);
    }

    const keel::u64 selN = sp.dataspace.selected_numel().value_or(0u);
    if (selN > 0u && numel > 0u) {
        keel::Array<keel::u8> repeatedFill(mr);
        repeatedFill.resize(keel::as<keel::usize>(selN) * bufDt.byte_size);
        for (keel::usize i = 0; i < keel::as<keel::usize>(selN); ++i) {
            keel::mem_copy(repeatedFill.data() + i * bufDt.byte_size, fillBytes.data(), bufDt.byte_size);
        }
        auto tmpStore = keel::make_unique_in<keel::hdf5::MemoryStore>(mr, mr);
        auto tmpFile = keel::hdf5::File::create_in_store(keel::move(tmpStore), {}, {}, mr);
        if (tmpFile.is_ok()) {
            keel::hdf5::Dataspace baseSp =
                (sp.dataspace.space_class() == keel::hdf5::SpaceClass::Simple)
                    ? keel::hdf5::Dataspace::simple(sp.dataspace.dims(), {}, mr).value()
                    : keel::hdf5::Dataspace::scalar(mr);
            if (auto ds = tmpFile->create_dataset("tmp", bufDt, baseSp); ds.is_ok()) {
                keel::discard(ds->write_all_raw(bufBytes.as_ref()));
                auto memSp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&selN, 1u), {}, mr);
                if (memSp.is_ok()) {
                    keel::discard(ds->write(bufDt, *memSp, sp.dataspace, repeatedFill.as_ref()));
                    if (auto updated = ds->read_all_raw(mr); updated.is_ok()) {
                        bufBytes = keel::move(*updated);
                    }
                }
            }
        }
    }

    const auto outDims = cDimsToColMajorDims(sp.dataspace.dims(), mr);
    outs[0] = decodeMemoryElementsToValue(bufDt, bufBytes.as_ref(), outDims.as_ref(), nullptr, nullptr, nullptr, false,
                                          mr, "H5D.fill");
}

void h5d_get_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5D.get_offset");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_offset", H5IdKind::Dataset);
    auto di = d.dataset.info(mr);
    if (!di.is_ok()) throwFromKeelError("H5D.get_offset", di.error());
    if (di->data_addr == keel::hdf5::kUndefAddr) {
        outs[0] = Value::scalar(-1.0, mr);
    } else {
        outs[0] = Value::scalar(keel::as<keel::f64>(di->data_addr), mr);
    }
}

void h5d_set_extent(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5D.set_extent");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &d = requireValidH5Id(args[0], "H5D.set_extent", H5IdKind::Dataset);
    const auto newDims = extractH5DimsVec(args[1], "H5D.set_extent", false, mr);
    auto err = d.dataset.set_extent(newDims.as_ref());
    if (err.is_err()) throwFromKeelError("H5D.set_extent", err);
}

void h5d_read(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 1u && args.size() != 5u) {
        throwH5Error("H5D.read", "expected 1 or 5 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.read", H5IdKind::Dataset);
    auto fileDtRes = d.dataset.datatype(mr);
    auto fileSpRes = d.dataset.dataspace(mr);
    if (!fileDtRes.is_ok()) throwFromKeelError("H5D.read", fileDtRes.error());
    if (!fileSpRes.is_ok()) throwFromKeelError("H5D.read", fileSpRes.error());

    keel::hdf5::Datatype readDt = fileDtRes->clone(mr);
    keel::hdf5::Dataspace fileSp = keel::move(fileSpRes.value());
    keel::SmallArray<keel::usize, 8> outColDims = cDimsToColMajorDims(fileSp.dims(), mr);

    if (args.size() == 5u) {
        bool isMlDef = false;
        keel::hdf5::Datatype reqDt = resolveDatatypeArg(args[1], mr, "H5D.read", &isMlDef);
        if (!isMlDef) readDt = keel::move(reqDt);

        if (const H5IdPayload *fsp = tryGetH5Id(args[3])) {
            if (!fsp->isValid() || fsp->kind != H5IdKind::Dataspace) throwH5Error("H5D.read", "bad file_space_id");
            fileSp = fsp->dataspace.clone(mr);
        }

        if (const H5IdPayload *msp = tryGetH5Id(args[2])) {
            if (!msp->isValid() || msp->kind != H5IdKind::Dataspace) throwH5Error("H5D.read", "bad mem_space_id");
            outColDims = cDimsToColMajorDims(msp->dataspace.dims(), mr);
            if (msp->dataspace.selection().kind() != keel::hdf5::SelectionKind::All) {
                ValueType vt = ValueType::DOUBLE;
                keel::hdf5::Datatype memDt;
                if (classifyNumericHdf5Type(readDt, vt, memDt)) {
                    Value out = Value::matrixND(outColDims.data(), keel::as<keel::i32>(outColDims.size()), vt, mr);
                    keel::MutByteRef dst = out.byteViewMut();
                    auto err = d.dataset.read(memDt, msp->dataspace, fileSp, dst);
                    if (err.is_err()) throwFromKeelError("H5D.read", err);
                    outs[0] = keel::move(out);
                    return;
                }
            }
        } else if (fileSp.selection().kind() != keel::hdf5::SelectionKind::All) {
            const keel::u64 selN = fileSp.selected_numel().value_or(0u);
            outColDims.clear();
            outColDims.push_back(keel::as<keel::usize>(selN));
            outColDims.push_back(1u);
        }
    }

    outs[0] = decodeMemoryElementsToValue(readDt, {}, outColDims.as_ref(), &d.dataset, &fileSp, nullptr,
                                          /*scalarFixedStrAsChar=*/false, mr, "H5D.read");
}

void h5d_write(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 6u, 6u, "H5D.write");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &d = requireValidH5Id(args[0], "H5D.write", H5IdKind::Dataset);
    const Value &data = args[5];

    auto fileDtRes = d.dataset.datatype(mr);
    auto fileSpRes = d.dataset.dataspace(mr);
    if (!fileDtRes.is_ok()) throwFromKeelError("H5D.write", fileDtRes.error());
    if (!fileSpRes.is_ok()) throwFromKeelError("H5D.write", fileSpRes.error());

    bool isMlDef = false;
    keel::hdf5::Datatype memDt = resolveDatatypeArg(args[1], mr, "H5D.write", &isMlDef);
    if (isMlDef) memDt = fileDtRes->clone(mr);

    keel::hdf5::Dataspace fileSp = keel::move(fileSpRes.value());
    if (const H5IdPayload *fsp = tryGetH5Id(args[3])) {
        if (!fsp->isValid() || fsp->kind != H5IdKind::Dataspace) throwH5Error("H5D.write", "bad file_space_id");
        fileSp = fsp->dataspace.clone(mr);
    }

    const keel::u64 selElems = fileSp.selected_numel().value_or(0u);
    keel::hdf5::Dataspace memSp(mr);
    if (const H5IdPayload *msp = tryGetH5Id(args[2])) {
        if (!msp->isValid() || msp->kind != H5IdKind::Dataspace) throwH5Error("H5D.write", "bad mem_space_id");
        memSp = msp->dataspace.clone(mr);
    } else {
        memSp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&selElems, 1u), {}, mr).value();
    }

    if (fileDtRes->is_vlen_string()) {
        keel::Array<keel::String> owned(mr);
        keel::Array<keel::StringRef> refs(mr);
        if (data.type() == ValueType::STRING) {
            owned.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                owned.push_back(numkit::strings::elem(data, i, mr));
                refs.push_back(owned.back().as_ref());
            }
        } else if (data.isCell()) {
            owned.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                owned.push_back(requireScalarText(numkit::cells::at(data, i), "H5D.write", "string"));
                refs.push_back(owned.back().as_ref());
            }
        } else if (data.type() == ValueType::CHAR) {
            owned.push_back(data.toString(mr));
            refs.push_back(owned.back().as_ref());
        }
        auto err = d.dataset.write_strings(fileSp, refs.as_ref());
        if (err.is_err()) throwFromKeelError("H5D.write", err);
        return;
    }

    if (fileDtRes->kind == keel::hdf5::TypeClass::VarLen && fileDtRes->base_type && data.isCell()) {
        keel::Array<keel::Array<keel::u8>> bufs(mr);
        keel::Array<keel::ByteRef> seqs(mr);
        for (keel::usize i = 0; i < data.numel(); ++i) {
            const Value &el = numkit::cells::at(data, i);
            keel::Array<keel::u8> b(mr);
            encodeValueForWrite(el, *fileDtRes->base_type, el.numel(), b, mr, "H5D.write");
            bufs.push_back(keel::move(b));
        }
        for (keel::usize i = 0; i < bufs.size(); ++i) seqs.push_back(bufs[i].as_ref());
        auto err = d.dataset.write_vlen_sequences(fileSp, seqs.as_ref());
        if (err.is_err()) throwFromKeelError("H5D.write", err);
        return;
    }

    const keel::usize memExtent = keel::as<keel::usize>(memSp.extent_numel().value_or(0u));
    keel::Array<keel::u8> rawBuf(mr);
    encodeValueForWrite(data, memDt, memExtent, rawBuf, mr, "H5D.write");
    auto err = d.dataset.write(memDt, memSp, fileSp, rawBuf.as_ref());
    if (err.is_err()) throwFromKeelError("H5D.write", err);
}

constexpr BuiltinEntry kH5dEntries[] = {
    {"H5D.create",           &h5d_create},
    {"H5D.open",             &h5d_open},
    {"H5D.close",            &h5d_close},
    {"H5D.flush",            &h5d_flush},
    {"H5D.refresh",          &h5d_refresh},
    {"H5D.read",             &h5d_read},
    {"H5D.write",            &h5d_write},
    {"H5D.set_extent",       &h5d_set_extent},
    {"H5D.extend",           &h5d_set_extent},
    {"H5D.fill",             &h5d_fill},
    {"H5D.get_space",        &h5d_get_space},
    {"H5D.get_space_status", &h5d_get_space_status},
    {"H5D.get_type",         &h5d_get_type},
    {"H5D.get_create_plist", &h5d_get_create_plist},
    {"H5D.get_access_plist", &h5d_get_access_plist},
    {"H5D.get_storage_size", &h5d_get_storage_size},
    {"H5D.get_offset",       &h5d_get_offset},
    {"H5D.vlen_get_buf_size",&h5d_vlen_get_buf_size},
};

} // namespace

void registerHdf5LowH5d(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5dEntries, sizeof(kH5dEntries) / sizeof(kH5dEntries[0])));
}

} // namespace numkit::hdf5::low
