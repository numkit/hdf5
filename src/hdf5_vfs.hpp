// src/hdf5_vfs.hpp
//
// Shared VFS <-> keel::hdf5 bridge, Fortran/C dimension adapters, and
// Value <-> HDF5 Datatype marshaling shared by `h5*` and `H5*` APIs.
#pragma once

#include <numkit/hdf5.hpp>

#include <keel/array.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/hdf5.h>
#include <keel/math.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <numkit/sys/fs_context.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/sys/vfs.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::hdf5::detail {

// ReadWriteStore adapter for non-native VirtualFS (e.g. WASM CallbackFS / in-memory FS):
// mutates an in-memory buffer and writes back through `fs->writeFileBytes(path, ...)` on flush/destroy.
class VfsMemoryWriteStore final : public keel::hdf5::ReadWriteStore {
public:
    VfsMemoryWriteStore(numkit::sys::VirtualFS *fs, keel::String path, keel::Array<keel::u8> initial,
                        keel::Allocator *alloc = nullptr) noexcept
        : fs_(fs), path_(keel::move(path)), mem_(keel::move(initial)), alloc_(alloc)
    {
        keel::unused(alloc_);
    }

    ~VfsMemoryWriteStore() noexcept override
    {
        if (dirty_ && fs_) {
            try {
                const keel::ByteRef b = mem_.bytes();
                fs_->writeFileBytes(path_.as_ref(),
                                    keel::StringRef(reinterpret_cast<const char *>(b.data()), b.size()));
                dirty_ = false;
            } catch (...) {
            }
        }
    }

    [[nodiscard]] keel::u64 size() const noexcept override { return mem_.size(); }

    [[nodiscard]] keel::Result<keel::usize> read_at(keel::u64 offset,
                                                    keel::MutByteRef buf) const noexcept override
    {
        return mem_.read_at(offset, buf);
    }

    [[nodiscard]] keel::ByteRef contiguous_view() const noexcept override { return mem_.contiguous_view(); }

    [[nodiscard]] bool is_writable() const noexcept override { return true; }

    [[nodiscard]] keel::Error write_at(keel::u64 offset, keel::ByteRef data) noexcept override
    {
        dirty_ = true;
        return mem_.write_at(offset, data);
    }

    [[nodiscard]] keel::Error truncate(keel::u64 new_size) noexcept override
    {
        dirty_ = true;
        return mem_.truncate(new_size);
    }

    [[nodiscard]] keel::Error flush() noexcept override
    {
        if (!dirty_ || !fs_) return keel::Error::ok();
        try {
            const keel::ByteRef b = mem_.bytes();
            fs_->writeFileBytes(path_.as_ref(),
                                keel::StringRef(reinterpret_cast<const char *>(b.data()), b.size()));
            dirty_ = false;
            return keel::Error::ok();
        } catch (...) {
            return keel::Error{keel::ErrorCode::IoError, 0};
        }
    }

private:
    numkit::sys::VirtualFS *fs_ = nullptr;
    keel::String path_;
    keel::hdf5::MemoryStore mem_;
    keel::Allocator *alloc_ = nullptr;
    bool dirty_ = false;
};

[[noreturn]] inline void throwH5Error(keel::StringRef fnName, keel::StringRef msg,
                                      keel::StringRef errIdSuffix = "hdf5libError")
{
    throw numkit::Error(keel::format("{}: {}", fnName, msg), 0, 0, fnName, "",
                        keel::format("nk:imagesci:{}:{}", fnName, errIdSuffix));
}

[[noreturn]] inline void throwFromKeelError(keel::StringRef fnName, keel::Error err,
                                            keel::StringRef context = {})
{
    keel::StringRef reason = "HDF5 operation failed";
    switch (err.code) {
        case keel::ErrorCode::NotFound:           reason = "object, group, dataset, or attribute not found"; break;
        case keel::ErrorCode::AlreadyExists:      reason = "target already exists"; break;
        case keel::ErrorCode::InvalidArgument:    reason = "invalid argument"; break;
        case keel::ErrorCode::InvalidData:        reason = "invalid or corrupted HDF5 format"; break;
        case keel::ErrorCode::OutOfRange:         reason = "selection or index out of range"; break;
        case keel::ErrorCode::PermissionDenied:   reason = "file is not open for writing"; break;
        case keel::ErrorCode::VerificationFailed: reason = "HDF5 metadata or filter checksum mismatch"; break;
        case keel::ErrorCode::EndOfFile:          reason = "unexpected end of HDF5 file"; break;
        case keel::ErrorCode::NotSupported:       reason = "unsupported HDF5 feature"; break;
        default: break;
    }
    if (!context.empty()) {
        throwH5Error(fnName, keel::format("{} ({})", reason, context));
    }
    throwH5Error(fnName, reason);
}

inline keel::String requireScalarText(const Value &v, keel::StringRef fnName, keel::StringRef argLabel)
{
    if (v.type() == ValueType::CHAR)
        return v.toString();
    if (v.type() == ValueType::STRING && v.numel() == 1u)
        return numkit::strings::elem(v, 0);
    throwH5Error(fnName, keel::format("{} must be a character vector or string scalar", argLabel), "badTextArg");
}

inline const FsContext &effectiveFs(const FsContext *fs)
{
    return fs ? *fs : FsContext::defaultNative();
}

inline FsContext::ResolvedPath resolveWithFs(const FsContext *fs, keel::StringRef userPath)
{
    return effectiveFs(fs).resolvePath(userPath);
}

inline FsContext::ResolvedPath resolveWithCtx(PluginContext *ctx, keel::StringRef userPath)
{
    if (ctx)
        return ctx->resolvePath(userPath);
    return FsContext::defaultNative().resolvePath(userPath);
}

inline keel::Allocator *ctxAlloc(PluginContext *ctx, keel::Allocator *fallback = nullptr) noexcept
{
    if (fallback) return fallback;
    return ctx ? ctx->allocator() : keel::default_allocator();
}

inline keel::Allocator *effectiveAlloc(keel::Allocator *mr) noexcept
{
    return mr ? mr : keel::default_allocator();
}

keel::hdf5::File openHdf5Read(FsContext *fs, keel::StringRef userPath, keel::StringRef fnName,
                              keel::String *outResolvedPath = nullptr,
                              const keel::hdf5::FileAccessProps &fapl = {},
                              keel::Allocator *mr = nullptr);

keel::hdf5::File openHdf5Read(PluginContext *ctx, keel::StringRef userPath, keel::StringRef fnName,
                              keel::String *outResolvedPath = nullptr,
                              const keel::hdf5::FileAccessProps &fapl = {},
                              keel::Allocator *mr = nullptr);

keel::hdf5::File openHdf5ReadWrite(FsContext *fs, keel::StringRef userPath, keel::StringRef fnName,
                                   const keel::hdf5::FileAccessProps &fapl = {},
                                   keel::Allocator *mr = nullptr);

keel::hdf5::File openHdf5ReadWrite(PluginContext *ctx, keel::StringRef userPath, keel::StringRef fnName,
                                   const keel::hdf5::FileAccessProps &fapl = {},
                                   keel::Allocator *mr = nullptr);

keel::hdf5::File createNewHdf5(FsContext *fs, keel::StringRef userPath, keel::hdf5::CreateMode mode,
                               const keel::hdf5::FileCreateProps &fcpl,
                               const keel::hdf5::FileAccessProps &fapl, keel::StringRef fnName,
                               keel::Allocator *mr = nullptr);

keel::hdf5::File createNewHdf5(PluginContext *ctx, keel::StringRef userPath, keel::hdf5::CreateMode mode,
                               const keel::hdf5::FileCreateProps &fcpl,
                               const keel::hdf5::FileAccessProps &fapl, keel::StringRef fnName,
                               keel::Allocator *mr = nullptr);

keel::hdf5::File openOrCreateHdf5ForWrite(FsContext *fs, keel::StringRef userPath, keel::StringRef fnName,
                                          keel::Allocator *mr = nullptr);

keel::hdf5::File openOrCreateHdf5ForWrite(PluginContext *ctx, keel::StringRef userPath, keel::StringRef fnName,
                                          keel::Allocator *mr = nullptr);

// Reverses C-order HDF5 dimensions `[c0, c1, ..., c_{R-1}]` into column-major dims `[c_{R-1}, ..., c0]`.
// For 0D scalar -> `[1, 1]`; for 1D `[N]` -> `[N, 1]` column vector.
inline keel::SmallArray<keel::usize, 8> cDimsToColMajorDims(keel::ArrayRef<keel::u64> cDims, keel::Allocator *alloc)
{
    keel::SmallArray<keel::usize, 8> mDims(alloc);
    if (cDims.empty()) {
        mDims.push_back(1u);
        mDims.push_back(1u);
        return mDims;
    }
    if (cDims.size() == 1u) {
        mDims.push_back(keel::as<keel::usize>(cDims[0]));
        mDims.push_back(1u);
        return mDims;
    }
    mDims.resize(cDims.size());
    for (keel::usize i = 0; i < cDims.size(); ++i) {
        mDims[i] = keel::as<keel::usize>(cDims[cDims.size() - 1u - i]);
    }
    return mDims;
}

// Builds a `1xR` double row vector reversing `cDims` (mapping `kUnlimitedDim` -> `+Inf`), or `[]` when `cDims.empty()`.
inline Value cDimsToInfoRowVector(keel::ArrayRef<keel::u64> cDims, keel::Allocator *mr)
{
    if (cDims.empty()) {
        return Value::Empty;
    }
    Value out = Value::matrixUninit(1u, cDims.size(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize i = 0; i < cDims.size(); ++i) {
        const keel::u64 v = cDims[cDims.size() - 1u - i];
        dst[i] = (v == keel::hdf5::kUnlimitedDim) ? keel::kInf : keel::as<keel::f64>(v);
    }
    return out;
}

// Maps primitive numeric HDF5 Datatype to `(ValueType, keel::hdf5::Datatype memType)`
inline bool classifyNumericHdf5Type(const keel::hdf5::Datatype &dt, ValueType &outVt, keel::hdf5::Datatype &outMem)
{
    using keel::hdf5::Datatype;
    using keel::hdf5::TypeClass;
    if (dt.kind == TypeClass::FloatingPoint) {
        if (dt.byte_size <= 4u) {
            outVt = ValueType::SINGLE;
            outMem = Datatype::float32();
        } else {
            outVt = ValueType::DOUBLE;
            outMem = Datatype::float64();
        }
        return true;
    }
    if (dt.kind == TypeClass::FixedPoint) {
        if (dt.fixed.is_signed) {
            if (dt.byte_size == 1u) { outVt = ValueType::INT8; outMem = Datatype::int8(); return true; }
            if (dt.byte_size == 2u) { outVt = ValueType::INT16; outMem = Datatype::int16(); return true; }
            if (dt.byte_size <= 4u) { outVt = ValueType::INT32; outMem = Datatype::int32(); return true; }
            outVt = ValueType::INT64;
            outMem = Datatype::int64();
            return true;
        }
        if (dt.byte_size == 1u) { outVt = ValueType::UINT8; outMem = Datatype::uint8(); return true; }
        if (dt.byte_size == 2u) { outVt = ValueType::UINT16; outMem = Datatype::uint16(); return true; }
        if (dt.byte_size <= 4u) { outVt = ValueType::UINT32; outMem = Datatype::uint32(); return true; }
        outVt = ValueType::UINT64;
        outMem = Datatype::uint64();
        return true;
    }
    return false;
}

Value decodeMemoryElementsToValue(const keel::hdf5::Datatype &dt, keel::ByteRef rawBytes,
                                  keel::ArrayRef<keel::usize> mDims,
                                  const keel::hdf5::Dataset *optDataset,
                                  const keel::hdf5::Dataspace *optFileSpace,
                                  const keel::hdf5::Attribute *optAttr,
                                  bool scalarFixedStrAsChar,
                                  keel::Allocator *mr, keel::StringRef fnName);

// Converts a numeric/logical ValueType to its canonical `keel::hdf5::Datatype`.
inline keel::hdf5::Datatype valueTypeToHdf5Datatype(const Value &v)
{
    using keel::hdf5::Datatype;
    if (v.isLogical()) return Datatype::uint8();
    switch (v.type()) {
        case ValueType::DOUBLE: return Datatype::float64();
        case ValueType::SINGLE: return Datatype::float32();
        case ValueType::INT8:   return Datatype::int8();
        case ValueType::UINT8:  return Datatype::uint8();
        case ValueType::INT16:  return Datatype::int16();
        case ValueType::UINT16: return Datatype::uint16();
        case ValueType::INT32:  return Datatype::int32();
        case ValueType::UINT32: return Datatype::uint32();
        case ValueType::INT64:  return Datatype::int64();
        case ValueType::UINT64: return Datatype::uint64();
        default:                return Datatype::float64();
    }
}

keel::String hdf5StandardTypeName(const keel::hdf5::Datatype &dt, keel::Allocator *mr);

inline keel::StringRef hdf5TypeClassString(const keel::hdf5::Datatype &dt) noexcept
{
    using keel::hdf5::TypeClass;
    if (dt.is_vlen_string()) return "H5T_STRING";
    switch (dt.kind) {
        case TypeClass::FixedPoint:    return "H5T_INTEGER";
        case TypeClass::FloatingPoint: return "H5T_FLOAT";
        case TypeClass::Time:          return "H5T_TIME";
        case TypeClass::String:        return "H5T_STRING";
        case TypeClass::Bitfield:      return "H5T_BITFIELD";
        case TypeClass::Opaque:        return "H5T_OPAQUE";
        case TypeClass::Compound:      return "H5T_COMPOUND";
        case TypeClass::Reference:     return "H5T_REFERENCE";
        case TypeClass::Enum:          return "H5T_ENUM";
        case TypeClass::VarLen:        return "H5T_VLEN";
        case TypeClass::Array:         return "H5T_ARRAY";
    }
    return "H5T_NO_CLASS";
}

} // namespace numkit::hdf5::detail
