// src/hdf5_high_rw.cpp
//
// High-level HDF5 dataset creation and hyperslab read/write API
// (`h5create`, `h5read`, `h5write`) backed by `keel::hdf5`.

#include "hdf5_vfs.hpp"

#include <keel/arena.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::hdf5 {

namespace {

using namespace numkit::hdf5::detail;

keel::hdf5::Datatype parseRefDatatypeName(keel::StringRef name, keel::StringRef fnName)
{
    using keel::hdf5::CharEncoding;
    using keel::hdf5::Datatype;
    if (name.equals_ignore_ascii_case("double")) return Datatype::float64();
    if (name.equals_ignore_ascii_case("single")) return Datatype::float32();
    if (name.equals_ignore_ascii_case("half"))   return Datatype::float16();
    if (name.equals_ignore_ascii_case("int8"))   return Datatype::int8();
    if (name.equals_ignore_ascii_case("uint8"))  return Datatype::uint8();
    if (name.equals_ignore_ascii_case("int16"))  return Datatype::int16();
    if (name.equals_ignore_ascii_case("uint16")) return Datatype::uint16();
    if (name.equals_ignore_ascii_case("int32"))  return Datatype::int32();
    if (name.equals_ignore_ascii_case("uint32")) return Datatype::uint32();
    if (name.equals_ignore_ascii_case("int64"))  return Datatype::int64();
    if (name.equals_ignore_ascii_case("uint64")) return Datatype::uint64();
    if (name.equals_ignore_ascii_case("string")) return Datatype::vlen_string(CharEncoding::Utf8);
    throwH5Error(fnName, keel::format("unsupported Datatype '{}'", name), "badDatatype");
}

void parseHyperslabArgs(keel::ArrayRef<Value> args, keel::usize baseIdx, keel::usize rank,
                        keel::ArrayRef<keel::u64> currentCDims, bool allowInfCount,
                        keel::SmallArray<keel::u64, 8> &outCStart,
                        keel::SmallArray<keel::u64, 8> &outCCount,
                        keel::SmallArray<keel::u64, 8> &outCStride,
                        keel::StringRef fnName)
{
    const Value &startV = args[baseIdx];
    const Value &countV = args[baseIdx + 1u];
    if (!startV.isNumeric() || startV.numel() != rank) {
        throwH5Error(fnName, "start must be a numeric vector matching dataset rank", "badStart");
    }
    if (!countV.isNumeric() || countV.numel() != rank) {
        throwH5Error(fnName, "count must be a numeric vector matching dataset rank", "badCount");
    }

    outCStart.resize(rank);
    outCCount.resize(rank);
    outCStride.resize(rank, 1u);

    keel::ArenaTemp scratch = keel::get_scratch();
    if (args.size() > baseIdx + 2u) {
        const Value &strideV = args[baseIdx + 2u];
        if (!strideV.isNumeric() || strideV.numel() != rank) {
            throwH5Error(fnName, "stride must be a numeric vector matching dataset rank", "badStride");
        }
        const auto strideD = coerce::viewDouble(strideV, scratch);
        for (keel::usize i = 0; i < rank; ++i) {
            const keel::f64 sv = strideD[rank - 1u - i];
            if (!keel::is_finite(sv) || sv < 1.0 || keel::as<keel::f64>(keel::as<keel::u64>(sv)) != sv) {
                throwH5Error(fnName, "stride elements must be positive integers >= 1", "badStride");
            }
            outCStride[i] = keel::as<keel::u64>(sv);
        }
    }

    const auto startD = coerce::viewDouble(startV, scratch);
    const auto countD = coerce::viewDouble(countV, scratch);
    for (keel::usize i = 0; i < rank; ++i) {
        const keel::f64 st1 = startD[rank - 1u - i];
        if (!keel::is_finite(st1) || st1 < 1.0 || keel::as<keel::f64>(keel::as<keel::u64>(st1)) != st1) {
            throwH5Error(fnName, "start indices must be 1-based positive integers", "badStart");
        }
        outCStart[i] = keel::as<keel::u64>(st1) - 1u;

        const keel::f64 cn = countD[rank - 1u - i];
        if (keel::is_nan(cn) || cn < 0.0) {
            throwH5Error(fnName, "count elements must be non-negative integers or Inf", "badCount");
        }
        if (!keel::is_finite(cn)) {
            if (!allowInfCount) {
                throwH5Error(fnName, "count cannot be Inf when writing", "infCountNotAllowed");
            }
            if (outCStart[i] >= currentCDims[i]) {
                outCCount[i] = 0u;
            } else {
                outCCount[i] = (currentCDims[i] - 1u - outCStart[i]) / outCStride[i] + 1u;
            }
        } else {
            if (keel::as<keel::f64>(keel::as<keel::u64>(cn)) != cn) {
                throwH5Error(fnName, "count elements must be integer-valued", "badCount");
            }
            outCCount[i] = keel::as<keel::u64>(cn);
        }
    }
}

} // namespace

void h5create(const Value &filenameVal, const Value &dsetVal, const Value &szArg,
              keel::ArrayRef<Value> opts, FsContext *fs, keel::Allocator *mr)
{
    if ((opts.size() & 1u) != 0u) {
        throwH5Error("h5create", "Name-Value arguments must occur in pairs", "oddNameValue");
    }
    mr = effectiveAlloc(mr);

    const keel::String filename = requireScalarText(filenameVal, "h5create", "filename");
    const keel::String dsetName = requireScalarText(dsetVal, "h5create", "datasetname");
    if (dsetName.empty() || dsetName[0] != '/') {
        throwH5Error("h5create", "datasetname must start with '/'", "badDatasetName");
    }

    if (!szArg.isNumeric() || szArg.isEmpty()) {
        throwH5Error("h5create", "size must be a non-empty numeric vector", "badSize");
    }

    const keel::usize rank = szArg.numel();
    keel::SmallArray<keel::u64, 8> cDims(mr);
    keel::SmallArray<keel::u64, 8> cMaxDims(mr);
    cDims.resize(rank);
    cMaxDims.resize(rank);
    bool hasInf = false;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto szD = coerce::viewDouble(szArg, scratch);
    for (keel::usize i = 0; i < rank; ++i) {
        const keel::f64 d = szD[rank - 1u - i];
        if (keel::is_nan(d) || d <= 0.0) {
            throwH5Error("h5create", "size elements must be positive integers or Inf", "badSizeValue");
        }
        if (!keel::is_finite(d)) {
            cDims[i] = 0u;
            cMaxDims[i] = keel::hdf5::kUnlimitedDim;
            hasInf = true;
        } else {
            const keel::u64 iv = keel::as<keel::u64>(d);
            if (keel::as<keel::f64>(iv) != d) {
                throwH5Error("h5create", "size elements must be integer-valued", "badSizeValue");
            }
            cDims[i] = iv;
            cMaxDims[i] = iv;
        }
    }

    keel::hdf5::Datatype dtype = keel::hdf5::Datatype::float64();
    keel::SmallArray<keel::u64, 8> cChunkDims(mr);
    bool hasChunk = false;
    bool hasDeflate = false;
    keel::u32 deflateLevel = 0u;
    bool useShuffle = false;
    bool useFletcher32 = false;
    bool hasCustomFilterId = false;
    keel::u16 customFilterId = 0u;
    bool hasCustomFilterParams = false;
    keel::Array<keel::u32> customFilterCd(mr);
    bool hasSzipMethod = false;
    keel::u32 szipOptionMask = 0u;
    bool hasSzipPpb = false;
    keel::u32 szipPixelsPerBlock = 16u;
    bool hasFill = false;
    const Value *fillValPtr = nullptr;
    keel::hdf5::CharEncoding textEnc = keel::hdf5::CharEncoding::Utf8;

    argcheck::ArgParser parser(opts, "h5create", 4u);
    parser.forEachRawNvPair(
        [&](keel::StringRef key, const Value &val) {
            if (key.equals_ignore_ascii_case("Datatype")) {
                const keel::String dtName = requireScalarText(val, "h5create", "Datatype");
                dtype = parseRefDatatypeName(dtName.as_ref(), "h5create");
            } else if (key.equals_ignore_ascii_case("ChunkSize")) {
                if (!val.isNumeric() || val.numel() != rank) {
                    throwH5Error("h5create", "ChunkSize must be a numeric vector matching dataset rank", "badChunkSize");
                }
                cChunkDims.resize(rank);
                keel::ArenaTemp chunkScratch = keel::get_scratch(mr);
                const auto valD = coerce::viewDouble(val, chunkScratch);
                for (keel::usize i = 0; i < rank; ++i) {
                    const keel::f64 cd = valD[rank - 1u - i];
                    if (!keel::is_finite(cd) || cd <= 0.0 || keel::as<keel::f64>(keel::as<keel::u64>(cd)) != cd) {
                        throwH5Error("h5create", "ChunkSize elements must be finite positive integers", "badChunkSize");
                    }
                    cChunkDims[i] = keel::as<keel::u64>(cd);
                    if (cMaxDims[i] != keel::hdf5::kUnlimitedDim && cChunkDims[i] > cMaxDims[i]) {
                        throwH5Error("h5create", "ChunkSize cannot exceed fixed dataset size", "chunkExceedsSize");
                    }
                }
                hasChunk = true;
            } else if (key.equals_ignore_ascii_case("Deflate")) {
                if (!val.isNumeric() || val.numel() != 1u) {
                    throwH5Error("h5create", "Deflate must be a scalar integer in 0..9", "badDeflate");
                }
                const keel::f64 lv = val.toScalar();
                if (!keel::is_finite(lv) || lv < 0.0 || lv > 9.0 || keel::as<keel::f64>(keel::as<keel::u32>(lv)) != lv) {
                    throwH5Error("h5create", "Deflate level must be an integer between 0 and 9", "badDeflate");
                }
                hasDeflate = true;
                deflateLevel = keel::as<keel::u32>(lv);
            } else if (key.equals_ignore_ascii_case("Shuffle")) {
                if ((!val.isLogical() && !val.isNumeric()) || val.numel() != 1u) {
                    throwH5Error("h5create", "Shuffle must be a logical or numeric scalar", "badShuffle");
                }
                useShuffle = val.isLogical() ? val.toBool() : (val.toScalar() != 0.0);
            } else if (key.equals_ignore_ascii_case("Fletcher32")) {
                if ((!val.isLogical() && !val.isNumeric()) || val.numel() != 1u) {
                    throwH5Error("h5create", "Fletcher32 must be a logical or numeric scalar", "badFletcher32");
                }
                useFletcher32 = val.isLogical() ? val.toBool() : (val.toScalar() != 0.0);
            } else if (key.equals_ignore_ascii_case("CustomFilterID")) {
                if (!val.isNumeric() || val.numel() != 1u) {
                    throwH5Error("h5create", "CustomFilterID must be a positive integer scalar", "badCustomFilterID");
                }
                const keel::f64 fid = val.toScalar();
                if (!keel::is_finite(fid) || fid < 1.0 || fid > 65535.0 ||
                    keel::as<keel::f64>(keel::as<keel::u16>(fid)) != fid) {
                    throwH5Error("h5create", "CustomFilterID must be an integer in 1..65535", "badCustomFilterID");
                }
                hasCustomFilterId = true;
                customFilterId = keel::as<keel::u16>(fid);
            } else if (key.equals_ignore_ascii_case("CustomFilterParameters")) {
                if (!val.isNumeric()) {
                    throwH5Error("h5create", "CustomFilterParameters must be numeric", "badCustomFilterParameters");
                }
                hasCustomFilterParams = true;
                customFilterCd.clear();
                customFilterCd.reserve(val.numel());
                keel::ArenaTemp cfScratch = keel::get_scratch(mr);
                const auto valD = coerce::viewDouble(val, cfScratch);
                for (keel::usize i = 0; i < val.numel(); ++i) {
                    const keel::f64 pv = valD[i];
                    if (!keel::is_finite(pv) || pv < 0.0 || pv > 4294967295.0) {
                        throwH5Error("h5create", "CustomFilterParameters values must be uint32-compatible non-negative integers",
                                     "badCustomFilterParameters");
                    }
                    customFilterCd.push_back(keel::as<keel::u32>(pv));
                }
            } else if (key.equals_ignore_ascii_case("SZIPEncodingMethod")) {
                const keel::String sm = requireScalarText(val, "h5create", "SZIPEncodingMethod");
                if (sm.equals_ignore_ascii_case("entropy")) {
                    szipOptionMask = 4u;
                } else if (sm.equals_ignore_ascii_case("nearestneighbor")) {
                    szipOptionMask = 32u;
                } else {
                    throwH5Error("h5create", "SZIPEncodingMethod must be 'entropy' or 'nearestneighbor'",
                                 "badSZIPEncodingMethod");
                }
                hasSzipMethod = true;
            } else if (key.equals_ignore_ascii_case("SZIPPixelsPerBlock")) {
                if (!val.isNumeric() || val.numel() != 1u) {
                    throwH5Error("h5create", "SZIPPixelsPerBlock must be an even integer in 2..32", "badSZIPPixelsPerBlock");
                }
                const keel::f64 ppb = val.toScalar();
                const keel::u32 ip = keel::as<keel::u32>(ppb);
                if (!keel::is_finite(ppb) || ppb < 2.0 || ppb > 32.0 || keel::as<keel::f64>(ip) != ppb || (ip & 1u) != 0u) {
                    throwH5Error("h5create", "SZIPPixelsPerBlock must be an even integer in 2..32", "badSZIPPixelsPerBlock");
                }
                hasSzipPpb = true;
                szipPixelsPerBlock = ip;
            } else if (key.equals_ignore_ascii_case("FillValue")) {
                hasFill = true;
                fillValPtr = &val;
            } else if (key.equals_ignore_ascii_case("TextEncoding")) {
                const keel::String enc = requireScalarText(val, "h5create", "TextEncoding");
                textEnc = enc.equals_ignore_ascii_case("system") ? keel::hdf5::CharEncoding::Ascii
                                                                 : keel::hdf5::CharEncoding::Utf8;
            } else {
                throwH5Error("h5create", keel::format("unknown parameter '{}'", key), "unknownOption");
            }
        },
        "nk:imagesci:h5create:badTextArg",
        "nk:imagesci:h5create:oddNameValue");

    if (hasCustomFilterParams && !hasCustomFilterId) {
        throwH5Error("h5create", "CustomFilterParameters requires CustomFilterID", "missingCustomFilterID");
    }
    if (hasSzipPpb && !hasSzipMethod) {
        throwH5Error("h5create", "SZIPPixelsPerBlock requires SZIPEncodingMethod", "missingSZIPEncodingMethod");
    }
    if (hasInf && !hasChunk) {
        throwH5Error("h5create", "ChunkSize must be specified when dataset size contains Inf", "missingChunkSize");
    }
    if ((hasDeflate || useShuffle || useFletcher32 || hasCustomFilterId || hasSzipMethod) && !hasChunk) {
        throwH5Error("h5create", "ChunkSize must be specified when filters are enabled", "filterRequiresChunking");
    }

    auto spRes = keel::hdf5::Dataspace::simple(cDims.as_ref(), cMaxDims.as_ref(), mr);
    if (!spRes.is_ok()) throwFromKeelError("h5create", spRes.error());

    keel::hdf5::DatasetCreateProps dcpl(mr);
    if (hasChunk) {
        dcpl.set_chunk(cChunkDims.as_ref());
        if (useShuffle) dcpl.filters.add_shuffle();
        if (hasDeflate) dcpl.filters.add_deflate(deflateLevel);
        if (hasSzipMethod) {
            keel::hdf5::FilterSpec sfs(mr);
            sfs.id = keel::hdf5::FilterId::kSzip;
            sfs.flags = keel::hdf5::FilterFlags::kOptional;
            sfs.name = keel::String::from("szip", mr);
            sfs.cd_values.push_back(szipOptionMask);
            sfs.cd_values.push_back(szipPixelsPerBlock);
            dcpl.filters.filters.push_back(keel::move(sfs));
        }
        if (hasCustomFilterId) {
            if (customFilterId == keel::hdf5::FilterId::kNBit && customFilterCd.empty()) {
                dcpl.filters.add_nbit();
            } else if (customFilterId == keel::hdf5::FilterId::kScaleOffset && customFilterCd.size() >= 2u) {
                dcpl.filters.add_scaleoffset(
                    keel::from_underlying<keel::hdf5::ScaleOffsetType>(customFilterCd[0]),
                    keel::bit_cast<keel::i32>(customFilterCd[1]));
            } else if (customFilterId == keel::hdf5::FilterId::kLz4 && customFilterCd.empty()) {
                dcpl.filters.add_lz4();
            } else {
                const keel::StringRef fnm =
                    (customFilterId == keel::hdf5::FilterId::kNBit)          ? keel::StringRef("nbit")
                    : (customFilterId == keel::hdf5::FilterId::kScaleOffset) ? keel::StringRef("scaleoffset")
                    : (customFilterId == keel::hdf5::FilterId::kLz4)         ? keel::StringRef("lz4")
                                                                             : keel::StringRef("custom");
                dcpl.filters.add_custom(customFilterId, keel::hdf5::FilterFlags::kOptional, fnm, customFilterCd.as_ref());
            }
        }
        if (useFletcher32) dcpl.filters.add_fletcher32();
    } else {
        dcpl.layout = keel::hdf5::LayoutClass::Contiguous;
    }

    if (hasFill && fillValPtr) {
        if (dtype.is_vlen_string()) {
            const keel::String fvStr = requireScalarText(*fillValPtr, "h5create", "FillValue");
            dcpl.set_fill_value_string(fvStr.as_ref());
        } else {
            if (!fillValPtr->isNumeric() || fillValPtr->numel() != 1u) {
                throwH5Error("h5create", "FillValue must be a numeric scalar matching Datatype", "badFillValue");
            }
            const keel::f64 fvScalar = fillValPtr->toScalar();
            keel::u8 rawFill[8] = {};
            auto cerr = keel::hdf5::convert_elements(
                keel::hdf5::Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8 *>(&fvScalar), 8u),
                dtype, keel::MutByteRef(rawFill, dtype.byte_size), 1u);
            if (cerr.is_err()) throwFromKeelError("h5create", cerr);
            dcpl.set_fill_value_bytes(keel::ByteRef(rawFill, dtype.byte_size));
        }
    }

    keel::hdf5::LinkCreateProps lcpl{};
    lcpl.create_intermediate_groups = true;
    lcpl.char_encoding = textEnc;

    keel::hdf5::File f = openOrCreateHdf5ForWrite(fs, filename.as_ref(), "h5create", mr);
    auto dsRes = f.create_dataset(dsetName.as_ref(), dtype, *spRes, lcpl, dcpl);
    if (!dsRes.is_ok()) throwFromKeelError("h5create", dsRes.error(), dsetName.as_ref());
    auto ferr = f.close();
    if (ferr.is_err()) throwFromKeelError("h5create", ferr);
}

Value h5read(const Value &filenameVal, const Value &dsetVal, keel::ArrayRef<Value> opts,
             FsContext *fs, keel::Allocator *mr)
{
    if (opts.size() != 0u && opts.size() != 2u && opts.size() != 3u) {
        throwH5Error("h5read", "expected 2, 4, or 5 arguments: h5read(filename, dataset, [start, count, [stride]])",
                     "wrongNumArgs");
    }
    mr = effectiveAlloc(mr);
    const keel::String filename = requireScalarText(filenameVal, "h5read", "filename");
    const keel::String dsetName = requireScalarText(dsetVal, "h5read", "datasetname");
    if (dsetName.empty() || dsetName[0] != '/') {
        throwH5Error("h5read", "datasetname must start with '/'", "badDatasetName");
    }

    keel::hdf5::File f = openHdf5Read(fs, filename.as_ref(), "h5read", nullptr, {}, mr);
    auto dsRes = f.open_dataset(dsetName.as_ref());
    if (!dsRes.is_ok()) throwFromKeelError("h5read", dsRes.error(), dsetName.as_ref());
    auto dtRes = dsRes->datatype(mr);
    auto spRes = dsRes->dataspace(mr);
    if (!dtRes.is_ok()) throwFromKeelError("h5read", dtRes.error());
    if (!spRes.is_ok()) throwFromKeelError("h5read", spRes.error());

    keel::hdf5::Dataspace fileSpace = keel::move(spRes.value());
    keel::SmallArray<keel::usize, 8> outColDims(mr);

    if (!opts.empty()) {
        const keel::usize rank = fileSpace.rank();
        if (rank == 0u) {
            throwH5Error("h5read", "start/count hyperslab indexing is not supported on scalar datasets", "scalarSlice");
        }
        keel::SmallArray<keel::u64, 8> cStart(mr);
        keel::SmallArray<keel::u64, 8> cCount(mr);
        keel::SmallArray<keel::u64, 8> cStride(mr);
        parseHyperslabArgs(opts, 0u, rank, fileSpace.dims(), /*allowInfCount=*/true, cStart, cCount, cStride, "h5read");
        auto herr = fileSpace.select_hyperslab(keel::hdf5::SelectOp::Set, cStart.as_ref(), cStride.as_ref(),
                                               cCount.as_ref(), {});
        if (herr.is_err() || !fileSpace.selection_valid()) {
            throwH5Error("h5read", "hyperslab selection exceeds dataset bounds", "selectionOutOfBounds");
        }
        outColDims = cDimsToColMajorDims(cCount.as_ref(), mr);
    } else {
        outColDims = cDimsToColMajorDims(fileSpace.dims(), mr);
    }

    return decodeMemoryElementsToValue(*dtRes, {}, outColDims.as_ref(), &dsRes.value(), &fileSpace, nullptr,
                                       /*scalarFixedStrAsChar=*/false, mr, "h5read");
}

void h5write(const Value &filenameVal, const Value &dsetVal, const Value &data,
             keel::ArrayRef<Value> opts, FsContext *fs, keel::Allocator *mr)
{
    if (opts.size() != 0u && opts.size() != 2u && opts.size() != 3u) {
        throwH5Error("h5write",
                     "expected 3, 5, or 6 arguments: h5write(filename, dataset, data, [start, count, [stride]])",
                     "wrongNumArgs");
    }
    mr = effectiveAlloc(mr);
    const keel::String filename = requireScalarText(filenameVal, "h5write", "filename");
    const keel::String dsetName = requireScalarText(dsetVal, "h5write", "datasetname");
    if (dsetName.empty() || dsetName[0] != '/') {
        throwH5Error("h5write", "datasetname must start with '/'", "badDatasetName");
    }

    keel::hdf5::File f = openHdf5ReadWrite(fs, filename.as_ref(), "h5write", {}, mr);
    auto dsRes = f.open_dataset(dsetName.as_ref());
    if (!dsRes.is_ok()) throwFromKeelError("h5write", dsRes.error(), dsetName.as_ref());
    keel::hdf5::Dataset &ds = dsRes.value();

    auto dtRes = ds.datatype(mr);
    auto spRes = ds.dataspace(mr);
    if (!dtRes.is_ok()) throwFromKeelError("h5write", dtRes.error());
    if (!spRes.is_ok()) throwFromKeelError("h5write", spRes.error());
    const keel::hdf5::Datatype &fileDt = dtRes.value();
    keel::hdf5::Dataspace fileSpace = keel::move(spRes.value());

    const keel::usize rank = fileSpace.rank();
    keel::usize expectedElems = 0u;

    if (!opts.empty()) {
        if (rank == 0u) {
            throwH5Error("h5write", "start/count hyperslab indexing is not supported on scalar datasets",
                         "scalarSlice");
        }
        keel::SmallArray<keel::u64, 8> cStart(mr);
        keel::SmallArray<keel::u64, 8> cCount(mr);
        keel::SmallArray<keel::u64, 8> cStride(mr);
        parseHyperslabArgs(opts, 0u, rank, fileSpace.dims(), /*allowInfCount=*/false, cStart, cCount, cStride,
                           "h5write");

        keel::SmallArray<keel::u64, 8> neededDims(mr);
        neededDims.resize(rank);
        bool needExtend = false;
        expectedElems = 1u;
        for (keel::usize d = 0; d < rank; ++d) {
            expectedElems *= keel::as<keel::usize>(cCount[d]);
            neededDims[d] = fileSpace.dims()[d];
            if (cCount[d] > 0u) {
                const keel::u64 maxCoord = cStart[d] + (cCount[d] - 1u) * cStride[d] + 1u;
                if (maxCoord > neededDims[d]) {
                    neededDims[d] = maxCoord;
                    needExtend = true;
                }
            }
        }
        if (needExtend) {
            auto exErr = ds.set_extent(neededDims.as_ref());
            if (exErr.is_err()) throwFromKeelError("h5write", exErr, "dataset extent exceeded");
            auto newSp = ds.dataspace(mr);
            if (!newSp.is_ok()) throwFromKeelError("h5write", newSp.error());
            fileSpace = keel::move(newSp.value());
        }
        auto herr = fileSpace.select_hyperslab(keel::hdf5::SelectOp::Set, cStart.as_ref(), cStride.as_ref(),
                                               cCount.as_ref(), {});
        if (herr.is_err() || !fileSpace.selection_valid()) {
            throwH5Error("h5write", "hyperslab selection exceeds dataset bounds", "selectionOutOfBounds");
        }
    } else {
        const auto mExpected = cDimsToColMajorDims(fileSpace.dims(), mr);
        const Dims &actualD = data.dims();
        bool shapeOk = (data.numel() == keel::as<keel::usize>(fileSpace.extent_numel().value_or(0u)));
        if (shapeOk && rank >= 2u) {
            for (keel::usize d = 0; d < rank; ++d) {
                const keel::usize gotDim = (keel::as<keel::i32>(d) < actualD.ndim())
                                               ? actualD.dim(keel::as<keel::i32>(d))
                                               : 1u;
                if (gotDim != mExpected[d]) {
                    shapeOk = false;
                    break;
                }
            }
        }
        if (!shapeOk) {
            throwH5Error("h5write", "data size does not match HDF5 dataset dimensions", "sizeMismatch");
        }
        expectedElems = data.numel();
    }

    if (data.numel() != expectedElems && !(data.type() == ValueType::CHAR && expectedElems == 1u)) {
        throwH5Error("h5write", "number of input elements does not match target selection", "countMismatch");
    }

    if (fileDt.is_vlen_string() || fileDt.is_fixed_string()) {
        keel::Array<keel::String> ownedStrs(mr);
        keel::Array<keel::StringRef> refs(mr);
        if (data.type() == ValueType::STRING) {
            ownedStrs.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                ownedStrs.push_back(strings::elem(data, i, mr));
                refs.push_back(ownedStrs.back().as_ref());
            }
        } else if (data.isCell()) {
            ownedStrs.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                ownedStrs.push_back(requireScalarText(cells::at(data, i), "h5write", "string cell element"));
                refs.push_back(ownedStrs.back().as_ref());
            }
        } else if (data.type() == ValueType::CHAR && expectedElems == 1u) {
            ownedStrs.push_back(data.toString(mr));
            refs.push_back(ownedStrs.back().as_ref());
        } else {
            throwH5Error("h5write", "string dataset requires string array, cellstr, or char vector", "badStringData");
        }
        auto werr = ds.write_strings(fileSpace, refs.as_ref());
        if (werr.is_err()) throwFromKeelError("h5write", werr);
    } else if (data.isNumeric() || data.isLogical()) {
        if (data.isComplex()) {
            throwH5Error("h5write", "complex values require a compound HDF5 dataset", "complexNotSupported");
        }
        const keel::u64 flatN = keel::as<keel::u64>(expectedElems);
        auto msp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
        if (!msp.is_ok()) throwFromKeelError("h5write", msp.error());

        if (data.isScalar() && data.type() == ValueType::DOUBLE && !data.isSparse()) {
            const keel::f64 sv = data.toScalar();
            auto werr = ds.write(keel::hdf5::Datatype::float64(), *msp, fileSpace,
                                 keel::ByteRef(reinterpret_cast<const keel::u8 *>(&sv), 8u));
            if (werr.is_err()) throwFromKeelError("h5write", werr);
        } else if (data.isScalar() && data.isLogical() && !data.isSparse()) {
            const keel::u8 bv = data.toBool() ? 1u : 0u;
            auto werr = ds.write(keel::hdf5::Datatype::uint8(), *msp, fileSpace, keel::ByteRef(&bv, 1u));
            if (werr.is_err()) throwFromKeelError("h5write", werr);
        } else {
            const keel::hdf5::Datatype memDt = valueTypeToHdf5Datatype(data);
            auto werr = ds.write(memDt, *msp, fileSpace, data.byteView());
            if (werr.is_err()) throwFromKeelError("h5write", werr);
        }
    } else {
        throwH5Error("h5write", "unsupported data type for h5write", "unsupportedDataType");
    }

    auto ferr = f.close();
    if (ferr.is_err()) throwFromKeelError("h5write", ferr);
}

} // namespace numkit::hdf5
