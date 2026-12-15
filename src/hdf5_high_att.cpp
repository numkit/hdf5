// src/hdf5_high_att.cpp
//
// High-level HDF5 attribute read/write API (`h5readatt`, `h5writeatt`)
// and shared VFS / datatype decoding definitions.

#include "hdf5_vfs.hpp"
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <keel/array.h>

namespace numkit::hdf5::detail {

namespace {

keel::hdf5::File openHdf5ReadResolved(const FsContext::ResolvedPath &resolved, keel::StringRef userPath,
                                      keel::StringRef fnName, keel::String *outResolvedPath,
                                      const keel::hdf5::FileAccessProps &fapl, keel::Allocator *mr)
{
    if (!resolved.fs || !resolved.fs->exists(resolved.path.as_ref())) {
        throwH5Error(fnName, keel::format("unable to open file '{}': file does not exist", userPath),
                     "fileOpenError");
    }
    if (outResolvedPath) {
        *outResolvedPath = resolved.path.clone(mr);
    }
    if (resolved.fs->name() == "native") {
        auto fres = keel::hdf5::File::open(resolved.path.as_ref(), keel::hdf5::OpenMode::ReadOnly, fapl, mr);
        if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
        return keel::move(fres.value());
    }
    auto reader = resolved.fs->openRead(resolved.path.as_ref());
    auto fres = keel::hdf5::File::open_owned_reader(keel::move(reader), fapl, mr);
    if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
    return keel::move(fres.value());
}

keel::hdf5::File openHdf5ReadWriteResolved(const FsContext::ResolvedPath &resolved, keel::StringRef userPath,
                                           keel::StringRef fnName, const keel::hdf5::FileAccessProps &fapl,
                                           keel::Allocator *mr)
{
    if (!resolved.fs || !resolved.fs->exists(resolved.path.as_ref())) {
        throwH5Error(fnName, keel::format("unable to open file '{}' for writing", userPath), "fileOpenError");
    }
    if (resolved.fs->name() == "native") {
        auto fres = keel::hdf5::File::open(resolved.path.as_ref(), keel::hdf5::OpenMode::ReadWrite, fapl, mr);
        if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
        return keel::move(fres.value());
    }
    keel::String raw = resolved.fs->readFileBytes(resolved.path.as_ref());
    keel::Array<keel::u8> init(mr);
    init.resize(raw.size());
    if (!raw.empty()) keel::mem_copy(init.data(), raw.data(), raw.size());
    keel::UniquePtr<keel::hdf5::ReadWriteStore> store =
        keel::make_unique_in<VfsMemoryWriteStore>(mr, resolved.fs, resolved.path.clone(mr), keel::move(init), mr);
    auto fres = keel::hdf5::File::open_store(keel::move(store), keel::hdf5::OpenMode::ReadWrite, fapl, mr);
    if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
    return keel::move(fres.value());
}

keel::hdf5::File createNewHdf5Resolved(const FsContext::ResolvedPath &resolved, keel::StringRef userPath,
                                       keel::hdf5::CreateMode mode, const keel::hdf5::FileCreateProps &fcpl,
                                       const keel::hdf5::FileAccessProps &fapl, keel::StringRef fnName,
                                       keel::Allocator *mr)
{
    if (!resolved.fs) {
        throwH5Error(fnName, keel::format("cannot resolve path '{}'", userPath), "fileCreateError");
    }
    if (mode == keel::hdf5::CreateMode::Exclusive && resolved.fs->exists(resolved.path.as_ref())) {
        throwH5Error(fnName, keel::format("file '{}' already exists", userPath), "fileExists");
    }
    if (resolved.fs->name() == "native") {
        auto fres = keel::hdf5::File::create(resolved.path.as_ref(), mode, fcpl, fapl, mr);
        if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
        return keel::move(fres.value());
    }
    keel::Array<keel::u8> empty(mr);
    keel::UniquePtr<keel::hdf5::ReadWriteStore> store =
        keel::make_unique_in<VfsMemoryWriteStore>(mr, resolved.fs, resolved.path.clone(mr), keel::move(empty), mr);
    auto fres = keel::hdf5::File::create_in_store(keel::move(store), fcpl, fapl, mr);
    if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
    return keel::move(fres.value());
}

keel::hdf5::File openOrCreateHdf5ForWriteResolved(const FsContext::ResolvedPath &resolved, keel::StringRef userPath,
                                                  keel::StringRef fnName, keel::Allocator *mr)
{
    if (resolved.fs && resolved.fs->exists(resolved.path.as_ref())) {
        return openHdf5ReadWriteResolved(resolved, userPath, fnName, {}, mr);
    }
    keel::hdf5::FileCreateProps fcpl{};
    keel::hdf5::FileAccessProps fapl{};
    fapl.libver_low = keel::hdf5::LibVer::V18;
    fapl.libver_high = keel::hdf5::LibVer::Latest;
    return createNewHdf5Resolved(resolved, userPath, keel::hdf5::CreateMode::Truncate, fcpl, fapl, fnName, mr);
}

} // namespace

keel::hdf5::File openHdf5Read(FsContext *fs, keel::StringRef userPath, keel::StringRef fnName,
                              keel::String *outResolvedPath, const keel::hdf5::FileAccessProps &fapl,
                              keel::Allocator *mr)
{
    mr = effectiveAlloc(mr);
    return openHdf5ReadResolved(resolveWithFs(fs, userPath), userPath, fnName, outResolvedPath, fapl, mr);
}

keel::hdf5::File openHdf5Read(PluginContext *ctx, keel::StringRef userPath, keel::StringRef fnName,
                              keel::String *outResolvedPath, const keel::hdf5::FileAccessProps &fapl,
                              keel::Allocator *mr)
{
    mr = ctxAlloc(ctx, mr);
    return openHdf5ReadResolved(resolveWithCtx(ctx, userPath), userPath, fnName, outResolvedPath, fapl, mr);
}

keel::hdf5::File openHdf5ReadWrite(FsContext *fs, keel::StringRef userPath, keel::StringRef fnName,
                                   const keel::hdf5::FileAccessProps &fapl, keel::Allocator *mr)
{
    mr = effectiveAlloc(mr);
    return openHdf5ReadWriteResolved(resolveWithFs(fs, userPath), userPath, fnName, fapl, mr);
}

keel::hdf5::File openHdf5ReadWrite(PluginContext *ctx, keel::StringRef userPath, keel::StringRef fnName,
                                   const keel::hdf5::FileAccessProps &fapl, keel::Allocator *mr)
{
    mr = ctxAlloc(ctx, mr);
    return openHdf5ReadWriteResolved(resolveWithCtx(ctx, userPath), userPath, fnName, fapl, mr);
}

keel::hdf5::File createNewHdf5(FsContext *fs, keel::StringRef userPath, keel::hdf5::CreateMode mode,
                               const keel::hdf5::FileCreateProps &fcpl, const keel::hdf5::FileAccessProps &fapl,
                               keel::StringRef fnName, keel::Allocator *mr)
{
    mr = effectiveAlloc(mr);
    return createNewHdf5Resolved(resolveWithFs(fs, userPath), userPath, mode, fcpl, fapl, fnName, mr);
}

keel::hdf5::File createNewHdf5(PluginContext *ctx, keel::StringRef userPath, keel::hdf5::CreateMode mode,
                               const keel::hdf5::FileCreateProps &fcpl, const keel::hdf5::FileAccessProps &fapl,
                               keel::StringRef fnName, keel::Allocator *mr)
{
    mr = ctxAlloc(ctx, mr);
    return createNewHdf5Resolved(resolveWithCtx(ctx, userPath), userPath, mode, fcpl, fapl, fnName, mr);
}

keel::hdf5::File openOrCreateHdf5ForWrite(FsContext *fs, keel::StringRef userPath, keel::StringRef fnName,
                                          keel::Allocator *mr)
{
    mr = effectiveAlloc(mr);
    return openOrCreateHdf5ForWriteResolved(resolveWithFs(fs, userPath), userPath, fnName, mr);
}

keel::hdf5::File openOrCreateHdf5ForWrite(PluginContext *ctx, keel::StringRef userPath, keel::StringRef fnName,
                                          keel::Allocator *mr)
{
    mr = ctxAlloc(ctx, mr);
    return openOrCreateHdf5ForWriteResolved(resolveWithCtx(ctx, userPath), userPath, fnName, mr);
}

Value decodeMemoryElementsToValue(const keel::hdf5::Datatype &dt, keel::ByteRef rawBytes,
                                  keel::ArrayRef<keel::usize> mDims,
                                  const keel::hdf5::Dataset *optDataset,
                                  const keel::hdf5::Dataspace *optFileSpace,
                                  const keel::hdf5::Attribute *optAttr,
                                  bool scalarFixedStrAsChar,
                                  keel::Allocator *mr, keel::StringRef fnName)
{
    using namespace keel::hdf5;

    keel::usize numel = 1u;
    for (keel::usize i = 0; i < mDims.size(); ++i) numel *= mDims[i];
    const keel::i32 nd = keel::as<keel::i32>(mDims.size());

    // 1. Numeric (Integer & Float, incl. Float16 -> SINGLE)
    ValueType vt = ValueType::DOUBLE;
    Datatype memDt;
    if (classifyNumericHdf5Type(dt, vt, memDt)) {
        Value out = (numel > 0u)
                        ? Value::matrixNDUninit(mDims.data(), nd, vt, mr)
                        : Value::matrixND(mDims.data(), nd, vt, mr);
        if (numel == 0u) return out;
        keel::MutByteRef dstBuf = out.byteViewMut();
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            if (!msp.is_ok()) throwFromKeelError(fnName, msp.error());
            auto err = optDataset->read(memDt, *msp, *optFileSpace, dstBuf);
            if (err.is_err()) throwFromKeelError(fnName, err);
        } else if (optAttr) {
            auto err = optAttr->read_into(memDt, dstBuf);
            if (err.is_err()) throwFromKeelError(fnName, err);
        } else {
            auto err = convert_elements(dt, rawBytes, memDt, dstBuf, numel);
            if (err.is_err()) throwFromKeelError(fnName, err);
        }
        return out;
    }

    // 2. Fixed & VLen Strings
    if (dt.is_fixed_string() || dt.is_vlen_string()) {
        keel::Array<keel::String> strs(mr);
        if (optDataset && optFileSpace) {
            auto sres = optDataset->read_strings(*optFileSpace, mr);
            if (!sres.is_ok()) throwFromKeelError(fnName, sres.error());
            strs = keel::move(sres.value());
        } else if (optAttr) {
            auto sres = optAttr->read_strings(mr);
            if (!sres.is_ok()) throwFromKeelError(fnName, sres.error());
            strs = keel::move(sres.value());
        } else if (dt.is_fixed_string()) {
            const keel::usize stride = dt.byte_size;
            for (keel::usize i = 0; i < numel && (i + 1u) * stride <= rawBytes.size(); ++i) {
                const keel::u8 *p = rawBytes.data() + i * stride;
                keel::usize len = stride;
                if (dt.str.pad == StringPad::SpacePad) {
                    while (len > 0u && p[len - 1u] == keel::as<keel::u8>(' ')) --len;
                } else {
                    keel::usize nul = 0u;
                    while (nul < len && p[nul] != 0u) ++nul;
                    len = nul;
                }
                strs.push_back(keel::String::from(keel::StringRef(reinterpret_cast<const char *>(p), len), mr));
            }
        }
        if (scalarFixedStrAsChar && dt.is_fixed_string() && numel == 1u) {
            return Value::fromString(strs.empty() ? keel::StringRef{} : strs[0].as_ref(), mr);
        }
        Value out = strings::arrayND(mDims.data(), nd, mr);
        for (keel::usize i = 0; i < numel && i < strs.size(); ++i) {
            strings::elemSet(out, i, strs[i].as_ref());
        }
        return out;
    }

    // 3. Compound -> scalar `struct` where each member is an `mDims`-shaped array
    if (dt.kind == TypeClass::Compound) {
        keel::Array<keel::u8> rawBuf(mr);
        keel::ByteRef src = rawBytes;
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            if (!msp.is_ok()) throwFromKeelError(fnName, msp.error());
            rawBuf.resize(numel * dt.byte_size);
            if (numel > 0u) {
                auto err = optDataset->read(dt, *msp, *optFileSpace, rawBuf.as_mut_ref());
                if (err.is_err()) throwFromKeelError(fnName, err);
            }
            src = rawBuf.as_ref();
        } else if (optAttr) {
            auto rres = optAttr->read_raw(mr);
            if (!rres.is_ok()) throwFromKeelError(fnName, rres.error());
            rawBuf = keel::move(rres.value());
            src = rawBuf.as_ref();
        }

        Value st = structs::create(mr);
        const keel::usize recStride = dt.byte_size;
        for (keel::usize m = 0; m < dt.members.size(); ++m) {
            const CompoundMember &cm = dt.members[m];
            if (!cm.type) continue;
            const keel::usize fSz = cm.type->byte_size;
            keel::Array<keel::u8> fieldBytes(mr);
            fieldBytes.resize(numel * fSz);
            for (keel::usize i = 0; i < numel; ++i) {
                if (i * recStride + cm.byte_offset + fSz <= src.size()) {
                    keel::mem_copy(fieldBytes.data() + i * fSz, src.data() + i * recStride + cm.byte_offset, fSz);
                }
            }
            Value fVal = decodeMemoryElementsToValue(*cm.type, fieldBytes.as_ref(), mDims, nullptr, nullptr, nullptr,
                                                     false, mr, fnName);
            structs::setField(st, 0, cm.name.as_ref(), keel::move(fVal));
        }
        return st;
    }

    // 4. Enum -> cell array of matching enum member names
    if (dt.kind == TypeClass::Enum && dt.base_type) {
        keel::Array<keel::u8> rawBuf(mr);
        keel::ByteRef src = rawBytes;
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            rawBuf.resize(numel * dt.byte_size);
            if (numel > 0u) {
                auto err = optDataset->read(dt, *msp, *optFileSpace, rawBuf.as_mut_ref());
                if (err.is_err()) throwFromKeelError(fnName, err);
            }
            src = rawBuf.as_ref();
        } else if (optAttr) {
            auto rres = optAttr->read_raw(mr);
            if (!rres.is_ok()) throwFromKeelError(fnName, rres.error());
            rawBuf = keel::move(rres.value());
            src = rawBuf.as_ref();
        }
        Value out = cells::createND(mDims.data(), nd, mr);
        const keel::usize esz = dt.byte_size;
        for (keel::usize i = 0; i < numel; ++i) {
            keel::StringRef matched = "";
            if ((i + 1u) * esz <= src.size()) {
                for (keel::usize k = 0; k < dt.enum_members.size(); ++k) {
                    if (dt.enum_members[k].raw_value.size() == esz &&
                        keel::mem_eq(dt.enum_members[k].raw_value.data(), src.data() + i * esz, esz)) {
                        matched = dt.enum_members[k].name.as_ref();
                        break;
                    }
                }
            }
            cells::atMut(out, i) = Value::fromString(matched, mr);
        }
        return out;
    }

    // 5. Array datatype -> prepend reversed array dimensions before dataset col-major dimensions
    if (dt.kind == TypeClass::Array && dt.base_type) {
        keel::Array<keel::u8> rawBuf(mr);
        keel::ByteRef src = rawBytes;
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            rawBuf.resize(numel * dt.byte_size);
            if (numel > 0u) {
                auto err = optDataset->read(dt, *msp, *optFileSpace, rawBuf.as_mut_ref());
                if (err.is_err()) throwFromKeelError(fnName, err);
            }
            src = rawBuf.as_ref();
        } else if (optAttr) {
            auto rres = optAttr->read_raw(mr);
            if (!rres.is_ok()) throwFromKeelError(fnName, rres.error());
            rawBuf = keel::move(rres.value());
            src = rawBuf.as_ref();
        }
        keel::SmallArray<keel::usize, 8> combined(mr);
        for (keel::usize a = 0; a < dt.array_dims.size(); ++a) {
            combined.push_back(keel::as<keel::usize>(dt.array_dims[dt.array_dims.size() - 1u - a]));
        }
        if (!(mDims.size() == 2u && mDims[0] == 1u && mDims[1] == 1u)) {
            for (keel::usize d = 0; d < mDims.size(); ++d) {
                if (d + 1u == mDims.size() && mDims.size() == 2u && mDims[1] == 1u) break;
                combined.push_back(mDims[d]);
            }
        }
        if (combined.size() == 1u) combined.push_back(1u);
        return decodeMemoryElementsToValue(*dt.base_type, src, combined.as_ref(), nullptr, nullptr, nullptr, false, mr,
                                           fnName);
    }

    // 6. Variable-Length numeric sequence -> Cell array of typed column vectors
    if (dt.kind == TypeClass::VarLen && dt.base_type && optDataset && optFileSpace) {
        auto seqsRes = optDataset->read_vlen_sequences(*optFileSpace, mr);
        if (!seqsRes.is_ok()) throwFromKeelError(fnName, seqsRes.error());
        const auto &seqs = seqsRes.value();
        Value cell = cells::createND(mDims.data(), nd, mr);
        const keel::usize baseSz = dt.base_type->byte_size;
        for (keel::usize i = 0; i < numel && i < seqs.size(); ++i) {
            const keel::usize cnt = (baseSz > 0u) ? (seqs[i].size() / baseSz) : 0u;
            const keel::usize seqDims[2] = {cnt, (cnt == 0u) ? 0u : 1u};
            cells::atMut(cell, i) = decodeMemoryElementsToValue(
                *dt.base_type, seqs[i].as_ref(), keel::ArrayRef<const keel::usize>(seqDims, 2u), nullptr, nullptr,
                nullptr, false, mr, fnName);
        }
        return cell;
    }

    // 7. Reference / Opaque / Bitfield -> uint8 raw bytes (`[byte_size, mDims...]`)
    const keel::usize elemBytes = dt.byte_size;
    keel::SmallArray<keel::usize, 8> byteDims(mr);
    byteDims.push_back(elemBytes);
    if (!(mDims.size() == 2u && mDims[0] == 1u && mDims[1] == 1u)) {
        for (keel::usize d = 0; d < mDims.size(); ++d) {
            if (d + 1u == mDims.size() && mDims.size() == 2u && mDims[1] == 1u) break;
            byteDims.push_back(mDims[d]);
        }
    } else {
        byteDims.push_back(1u);
    }
    Value out = Value::matrixND(byteDims.data(), keel::as<keel::i32>(byteDims.size()), ValueType::UINT8, mr);
    if (numel > 0u && elemBytes > 0u) {
        keel::MutByteRef dst(out.dataMut<keel::u8>(), out.rawBytes());
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            auto err = optDataset->read(dt, *msp, *optFileSpace, dst);
            if (err.is_err()) throwFromKeelError(fnName, err);
        } else if (optAttr) {
            auto err = optAttr->read_into(dt, dst);
            if (err.is_err()) throwFromKeelError(fnName, err);
        } else if (rawBytes.size() >= dst.size()) {
            keel::mem_copy(dst.data(), rawBytes.data(), dst.size());
        }
    }
    return out;
}

keel::String hdf5StandardTypeName(const keel::hdf5::Datatype &dt, keel::Allocator *mr)
{
    using namespace keel::hdf5;
    const bool le = (dt.fixed.endian == Endian::Little);
    const bool fltLe = (dt.flt.endian == Endian::Little);
    if (dt.kind == TypeClass::FloatingPoint) {
        if (dt.byte_size == 2u && dt.flt.bit_precision == 16u)
            return keel::String::from(fltLe ? "H5T_IEEE_F16LE" : "H5T_IEEE_F16BE", mr);
        if (dt.byte_size == 4u && dt.flt.bit_precision == 32u)
            return keel::String::from(fltLe ? "H5T_IEEE_F32LE" : "H5T_IEEE_F32BE", mr);
        if (dt.byte_size == 8u && dt.flt.bit_precision == 64u)
            return keel::String::from(fltLe ? "H5T_IEEE_F64LE" : "H5T_IEEE_F64BE", mr);
        return keel::String(keel::format("{}-bit floating-point", dt.flt.bit_precision), mr);
    }
    if (dt.kind == TypeClass::FixedPoint) {
        const keel::u32 bits = dt.byte_size * 8u;
        if (dt.fixed.bit_precision == bits && dt.fixed.bit_offset == 0u) {
            if (dt.fixed.is_signed) {
                if (dt.byte_size == 1u) return keel::String::from(le ? "H5T_STD_I8LE" : "H5T_STD_I8BE", mr);
                if (dt.byte_size == 2u) return keel::String::from(le ? "H5T_STD_I16LE" : "H5T_STD_I16BE", mr);
                if (dt.byte_size == 4u) return keel::String::from(le ? "H5T_STD_I32LE" : "H5T_STD_I32BE", mr);
                if (dt.byte_size == 8u) return keel::String::from(le ? "H5T_STD_I64LE" : "H5T_STD_I64BE", mr);
            } else {
                if (dt.byte_size == 1u) return keel::String::from(le ? "H5T_STD_U8LE" : "H5T_STD_U8BE", mr);
                if (dt.byte_size == 2u) return keel::String::from(le ? "H5T_STD_U16LE" : "H5T_STD_U16BE", mr);
                if (dt.byte_size == 4u) return keel::String::from(le ? "H5T_STD_U32LE" : "H5T_STD_U32BE", mr);
                if (dt.byte_size == 8u) return keel::String::from(le ? "H5T_STD_U64LE" : "H5T_STD_U64BE", mr);
            }
        }
        return keel::String(
            keel::format("{}-bit {} integer", bits, dt.fixed.is_signed ? "signed" : "unsigned"), mr);
    }
    if (dt.kind == TypeClass::Reference) {
        return keel::String::from(
            (dt.ref_kind == RefType::DatasetRegion1 || dt.ref_kind == RefType::DatasetRegion2)
                ? "H5R_DATASET_REGION"
                : "H5R_OBJECT",
            mr);
    }
    if (dt.kind == TypeClass::Bitfield) {
        if (dt.byte_size == 1u) return keel::String::from(le ? "H5T_STD_B8LE" : "H5T_STD_B8BE", mr);
        if (dt.byte_size == 2u) return keel::String::from(le ? "H5T_STD_B16LE" : "H5T_STD_B16BE", mr);
        if (dt.byte_size == 4u) return keel::String::from(le ? "H5T_STD_B32LE" : "H5T_STD_B32BE", mr);
        if (dt.byte_size == 8u) return keel::String::from(le ? "H5T_STD_B64LE" : "H5T_STD_B64BE", mr);
    }
    return keel::String(mr);
}

} // namespace numkit::hdf5::detail

namespace numkit::hdf5 {

namespace {

using namespace numkit::hdf5::detail;

template <class OwnerHandle>
void writeOrReplaceAttributeOn(OwnerHandle &owner, keel::StringRef attrName, const Value &val,
                               keel::hdf5::CharEncoding textEnc, keel::Allocator *mr)
{
    using namespace keel::hdf5;
    if (owner.has_attribute(attrName)) {
        auto derr = owner.delete_attribute(attrName);
        if (derr.is_err()) throwFromKeelError("h5writeatt", derr, attrName);
    }

    AttributeCreateProps acpl{};
    acpl.char_encoding = textEnc;

    if (val.type() == ValueType::CHAR) {
        const keel::String s = val.toString(mr);
        const keel::u32 byteLen = s.empty() ? 1u : keel::as<keel::u32>(s.size());
        const Datatype dt = Datatype::fixed_string(byteLen, textEnc, StringPad::NullPad, mr);
        const Dataspace sp = Dataspace::scalar(mr);
        auto aRes = owner.create_attribute(attrName, dt, sp, acpl, mr);
        if (!aRes.is_ok()) throwFromKeelError("h5writeatt", aRes.error(), attrName);
        if (!s.empty()) {
            const keel::StringRef sr = s.as_ref();
            auto werr = aRes->write_strings(keel::ArrayRef<const keel::StringRef>(&sr, 1u));
            if (werr.is_err()) throwFromKeelError("h5writeatt", werr, attrName);
        }
        return;
    }

    if (val.type() == ValueType::STRING) {
        const Datatype dt = Datatype::vlen_string(textEnc, StringPad::NullTerm, mr);
        Dataspace sp(mr);
        if (val.numel() == 1u) {
            sp = Dataspace::scalar(mr);
        } else {
            const Dims &d = val.dims();
            keel::SmallArray<keel::u64, 8> cDims(mr);
            cDims.resize(keel::as<keel::usize>(d.ndim()));
            for (keel::i32 k = 0; k < d.ndim(); ++k) {
                cDims[keel::as<keel::usize>(d.ndim() - 1 - k)] = keel::as<keel::u64>(d.dim(k));
            }
            auto sres = Dataspace::simple(cDims.as_ref(), {}, mr);
            if (!sres.is_ok()) throwFromKeelError("h5writeatt", sres.error());
            sp = keel::move(sres.value());
        }
        auto aRes = owner.create_attribute(attrName, dt, sp, acpl, mr);
        if (!aRes.is_ok()) throwFromKeelError("h5writeatt", aRes.error(), attrName);
        keel::Array<keel::String> owned(mr);
        keel::Array<keel::StringRef> refs(mr);
        owned.reserve(val.numel());
        refs.reserve(val.numel());
        for (keel::usize i = 0; i < val.numel(); ++i) {
            owned.push_back(strings::elem(val, i, mr));
            refs.push_back(owned.back().as_ref());
        }
        auto werr = aRes->write_strings(refs.as_ref());
        if (werr.is_err()) throwFromKeelError("h5writeatt", werr, attrName);
        return;
    }

    if (val.isNumeric() || val.isLogical()) {
        if (val.isComplex()) {
            throwH5Error("h5writeatt", "complex attributes require low-level compound H5A API", "complexAttr");
        }
        const Datatype dt = valueTypeToHdf5Datatype(val);
        Dataspace sp(mr);
        if (val.isEmpty()) {
            sp = Dataspace::null_space(mr);
        } else if (val.numel() == 1u) {
            sp = Dataspace::scalar(mr);
        } else {
            const Dims &d = val.dims();
            if (d.ndim() == 2 && (d.rows() == 1u || d.cols() == 1u)) {
                const keel::u64 len1 = keel::as<keel::u64>(val.numel());
                auto sres = Dataspace::simple(keel::ArrayRef<const keel::u64>(&len1, 1u), {}, mr);
                if (!sres.is_ok()) throwFromKeelError("h5writeatt", sres.error());
                sp = keel::move(sres.value());
            } else {
                keel::SmallArray<keel::u64, 8> cDims(mr);
                cDims.resize(keel::as<keel::usize>(d.ndim()));
                for (keel::i32 k = 0; k < d.ndim(); ++k) {
                    cDims[keel::as<keel::usize>(d.ndim() - 1 - k)] = keel::as<keel::u64>(d.dim(k));
                }
                auto sres = Dataspace::simple(cDims.as_ref(), {}, mr);
                if (!sres.is_ok()) throwFromKeelError("h5writeatt", sres.error());
                sp = keel::move(sres.value());
            }
        }

        auto aRes = owner.create_attribute(attrName, dt, sp, acpl, mr);
        if (!aRes.is_ok()) throwFromKeelError("h5writeatt", aRes.error(), attrName);
        if (val.isEmpty()) return;

        if (val.isScalar() && val.type() == ValueType::DOUBLE && !val.isSparse()) {
            const keel::f64 sv = val.toScalar();
            auto werr = aRes->write_from(Datatype::float64(),
                                         keel::ByteRef(reinterpret_cast<const keel::u8 *>(&sv), 8u));
            if (werr.is_err()) throwFromKeelError("h5writeatt", werr);
        } else if (val.isScalar() && val.isLogical() && !val.isSparse()) {
            const keel::u8 bv = val.toBool() ? 1u : 0u;
            auto werr = aRes->write_from(Datatype::uint8(), keel::ByteRef(&bv, 1u));
            if (werr.is_err()) throwFromKeelError("h5writeatt", werr);
        } else {
            auto werr = aRes->write_from(dt, val.byteView());
            if (werr.is_err()) throwFromKeelError("h5writeatt", werr);
        }
        return;
    }

    throwH5Error("h5writeatt", "unsupported value type for attribute", "badAttributeType");
}

} // namespace

Value h5readatt(const Value &filenameVal, const Value &locVal, const Value &attrVal,
                keel::ArrayRef<Value> opts, FsContext *fs, keel::Allocator *mr)
{
    if (opts.size() != 0u && opts.size() != 2u) {
        throwH5Error("h5readatt", "expected 3 or 5 arguments", "wrongNumArgs");
    }
    mr = effectiveAlloc(mr);
    const keel::String filename = requireScalarText(filenameVal, "h5readatt", "filename");
    const keel::String loc = requireScalarText(locVal, "h5readatt", "location");
    const keel::String attrName = requireScalarText(attrVal, "h5readatt", "attr");
    if (loc.empty() || loc[0] != '/') {
        throwH5Error("h5readatt", "location must start with '/'", "badLocation");
    }
    if (opts.size() == 2u) {
        const keel::String key = requireScalarText(opts[0], "h5readatt", "option");
        if (!key.equals_ignore_ascii_case("TextEncoding")) {
            throwH5Error("h5readatt", keel::format("unknown parameter '{}'", key.as_ref()), "unknownOption");
        }
        keel::discard(requireScalarText(opts[1], "h5readatt", "TextEncoding"));
    }

    keel::hdf5::File f = openHdf5Read(fs, filename.as_ref(), "h5readatt", nullptr, {}, mr);
    keel::Result<keel::hdf5::Attribute> aRes = keel::Error{keel::ErrorCode::NotFound, 0};

    if (loc.as_ref() == "/") {
        aRes = f.root().open_attribute(attrName.as_ref(), mr);
    } else {
        auto oi = f.root().child_object_info(loc.as_ref());
        if (!oi.is_ok()) throwFromKeelError("h5readatt", oi.error(), loc.as_ref());
        if (oi->type == keel::hdf5::ObjectType::Group) {
            auto g = f.open_group(loc.as_ref());
            if (!g.is_ok()) throwFromKeelError("h5readatt", g.error());
            aRes = g->open_attribute(attrName.as_ref(), mr);
        } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
            auto d = f.open_dataset(loc.as_ref());
            if (!d.is_ok()) throwFromKeelError("h5readatt", d.error());
            aRes = d->open_attribute(attrName.as_ref(), mr);
        } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
            auto t = f.open_datatype(loc.as_ref());
            if (!t.is_ok()) throwFromKeelError("h5readatt", t.error());
            aRes = t->open_attribute(attrName.as_ref(), mr);
        }
    }
    if (!aRes.is_ok()) throwFromKeelError("h5readatt", aRes.error(), attrName.as_ref());

    const auto &attr = aRes.value();
    const auto mDims = cDimsToColMajorDims(attr.dataspace().dims(), mr);
    return decodeMemoryElementsToValue(attr.datatype(), {}, mDims.as_ref(), nullptr, nullptr, &attr,
                                       /*scalarFixedStrAsChar=*/true, mr, "h5readatt");
}

void h5writeatt(const Value &filenameVal, const Value &locVal, const Value &attrVal, const Value &val,
                keel::ArrayRef<Value> opts, FsContext *fs, keel::Allocator *mr)
{
    if (opts.size() != 0u && opts.size() != 2u) {
        throwH5Error("h5writeatt", "expected 4 or 6 arguments", "wrongNumArgs");
    }
    mr = effectiveAlloc(mr);
    const keel::String filename = requireScalarText(filenameVal, "h5writeatt", "filename");
    const keel::String loc = requireScalarText(locVal, "h5writeatt", "location");
    const keel::String attrName = requireScalarText(attrVal, "h5writeatt", "attr");
    if (loc.empty() || loc[0] != '/') {
        throwH5Error("h5writeatt", "location must start with '/'", "badLocation");
    }

    keel::hdf5::CharEncoding textEnc = keel::hdf5::CharEncoding::Utf8;
    if (opts.size() == 2u) {
        const keel::String key = requireScalarText(opts[0], "h5writeatt", "option");
        if (!key.equals_ignore_ascii_case("TextEncoding")) {
            throwH5Error("h5writeatt", keel::format("unknown parameter '{}'", key.as_ref()), "unknownOption");
        }
        const keel::String enc = requireScalarText(opts[1], "h5writeatt", "TextEncoding");
        textEnc = enc.equals_ignore_ascii_case("system") ? keel::hdf5::CharEncoding::Ascii
                                                         : keel::hdf5::CharEncoding::Utf8;
    }

    keel::hdf5::File f = openHdf5ReadWrite(fs, filename.as_ref(), "h5writeatt", {}, mr);
    if (loc.as_ref() == "/") {
        keel::hdf5::Group rootGrp = f.root();
        writeOrReplaceAttributeOn(rootGrp, attrName.as_ref(), val, textEnc, mr);
    } else {
        auto oi = f.root().child_object_info(loc.as_ref());
        if (!oi.is_ok()) throwFromKeelError("h5writeatt", oi.error(), loc.as_ref());
        if (oi->type == keel::hdf5::ObjectType::Group) {
            auto g = f.open_group(loc.as_ref());
            if (!g.is_ok()) throwFromKeelError("h5writeatt", g.error());
            writeOrReplaceAttributeOn(*g, attrName.as_ref(), val, textEnc, mr);
        } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
            auto d = f.open_dataset(loc.as_ref());
            if (!d.is_ok()) throwFromKeelError("h5writeatt", d.error());
            writeOrReplaceAttributeOn(*d, attrName.as_ref(), val, textEnc, mr);
        } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
            auto t = f.open_datatype(loc.as_ref());
            if (!t.is_ok()) throwFromKeelError("h5writeatt", t.error());
            writeOrReplaceAttributeOn(*t, attrName.as_ref(), val, textEnc, mr);
        } else {
            throwH5Error("h5writeatt", "invalid target object for attribute");
        }
    }

    auto ferr = f.close();
    if (ferr.is_err()) throwFromKeelError("h5writeatt", ferr);
}

} // namespace numkit::hdf5
