// src/hdf5_low_helpers.hpp
//
// Shared `H5ML.id` handle object model, property-list state,
// and location/type resolution helpers for `numkit::hdf5::low`.
#pragma once

#include "hdf5_low_registry.hpp"

#include <keel/arena.h>
#include <keel/atomic.h>
#include <keel/array.h>
#include <numkit/value/object.hpp>

namespace numkit::hdf5::low {

using namespace numkit::hdf5::detail;

struct H5IdPayload;

struct MountedFileEntry {
    keel::hdf5::Addr parentGroupAddr = keel::hdf5::kUndefAddr;
    keel::String mountName;
    keel::Arc<struct SharedFileBox> childFile;

    explicit MountedFileEntry(keel::Allocator *alloc = nullptr) noexcept : mountName(alloc) {}
};

struct SharedFileBox {
    keel::hdf5::File file;
    keel::String path;
    bool writable = false;
    bool swmrWrite = false;
    Value mdcConfig;
    keel::Array<H5IdPayload *> openHandles;
    keel::Array<MountedFileEntry> mounts;

    explicit SharedFileBox(keel::Allocator *alloc = nullptr) noexcept
        : path(alloc), mdcConfig(Value::Empty), openHandles(alloc), mounts(alloc)
    {}

    void registerHandle(H5IdPayload *p)
    {
        if (!p) return;
        for (keel::usize i = 0; i < openHandles.size(); ++i) {
            if (openHandles[i] == p) return;
        }
        openHandles.push_back(p);
    }

    void unregisterHandle(H5IdPayload *p) noexcept
    {
        for (keel::usize i = 0; i < openHandles.size(); ++i) {
            if (openHandles[i] == p) {
                openHandles[i] = openHandles.back();
                openHandles.pop_back();
                return;
            }
        }
    }
};

struct CustomPropEntry {
    keel::String name;
    Value value;

    explicit CustomPropEntry(keel::Allocator *alloc = nullptr) noexcept : name(alloc), value(Value::Empty) {}

    CustomPropEntry clone(keel::Allocator *alloc = nullptr) const
    {
        CustomPropEntry out(alloc);
        out.name = name.clone(alloc);
        out.value = value;
        return out;
    }
};

struct PropListBox {
    PListKind cls = PListKind::DatasetCreate;
    keel::hdf5::FileCreateProps fcpl{};
    keel::hdf5::FileAccessProps fapl{};
    keel::hdf5::GroupCreateProps gcpl{};
    keel::hdf5::LinkCreateProps lcpl{};
    keel::hdf5::LinkAccessProps lapl;
    keel::hdf5::DatasetCreateProps dcpl;
    keel::hdf5::DatasetAccessProps dapl;
    keel::hdf5::DatasetTransferProps dxpl{};
    keel::hdf5::AttributeCreateProps acpl{};

    // Extended FAPL / FCPL / DCPL / DAPL / OCPL / DXPL & generic properties
    keel::i64 driverId = 0; // 0=sec2, 1=stdio, 2=core, 3=family, 4=multi, 5=split, 6=log
    keel::usize coreIncrement = 65536u;
    bool coreBackingStore = false;
    keel::u64 familyMembSize = 0u;
    keel::u64 familyOffset = 0u;
    keel::i64 multiMembMap[6] = {0, 1, 2, 3, 4, 5};
    keel::u64 multiMembAddr[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    bool multiRelax = false;
    keel::i64 multiType = 0;
    keel::i64 fcloseDegree = 0;
    keel::usize sieveBufSize = 65536u;
    keel::u64 smallDataBlockSize = 2048u;
    bool gcReferences = false;
    keel::u32 metadataReadAttempts = 1u;
    keel::u64 relaxIntegrityFlags = 0u;
    keel::usize pageBufSize = 0u;
    keel::u32 pageMinMetaPerc = 0u;
    keel::u32 pageMinRawPerc = 0u;
    keel::f64 cacheW0 = 0.75;
    keel::i32 cacheMdcNelmts = 0;
    Value mdcConfig;

    keel::i64 fileSpaceStrategy = 0;
    bool fileSpacePersist = false;
    keel::u64 fileSpaceThreshold = 1u;
    keel::u64 fileSpacePageSize = 4096u;

    keel::u32 chunkOpts = 0u;
    keel::i64 virtualView = 1; // H5D_VDS_LAST_AVAILABLE = 1
    keel::u64 virtualPrintfGap = 0u;

    keel::i64 edcCheck = 1; // H5Z_ENABLE_EDC = 1
    keel::f64 btreeRatioLeft = 0.1;
    keel::f64 btreeRatioMiddle = 0.5;
    keel::f64 btreeRatioRight = 0.9;
    keel::usize hyperVectorSize = 1024u;
    bool preserve = false;
    keel::u32 copyObjectFlags = 0u;

    keel::Array<CustomPropEntry> customProps;

    explicit PropListBox(keel::Allocator *alloc = nullptr) noexcept
        : lapl(alloc), dcpl(alloc), dapl(alloc), mdcConfig(Value::Empty), customProps(alloc)
    {}

    PropListBox clone(keel::Allocator *alloc = nullptr) const
    {
        PropListBox out(alloc);
        out.cls = cls;
        out.fcpl = fcpl;
        out.fapl = fapl;
        out.gcpl = gcpl;
        out.lcpl = lcpl;
        out.lapl = lapl.clone(alloc);
        out.dcpl = dcpl.clone(alloc);
        out.dapl = dapl.clone(alloc);
        out.dxpl = dxpl;
        out.acpl = acpl;
        out.driverId = driverId;
        out.coreIncrement = coreIncrement;
        out.coreBackingStore = coreBackingStore;
        out.familyMembSize = familyMembSize;
        out.familyOffset = familyOffset;
        for (keel::usize i = 0; i < 6u; ++i) {
            out.multiMembMap[i] = multiMembMap[i];
            out.multiMembAddr[i] = multiMembAddr[i];
        }
        out.multiRelax = multiRelax;
        out.multiType = multiType;
        out.fcloseDegree = fcloseDegree;
        out.sieveBufSize = sieveBufSize;
        out.smallDataBlockSize = smallDataBlockSize;
        out.gcReferences = gcReferences;
        out.metadataReadAttempts = metadataReadAttempts;
        out.relaxIntegrityFlags = relaxIntegrityFlags;
        out.pageBufSize = pageBufSize;
        out.pageMinMetaPerc = pageMinMetaPerc;
        out.pageMinRawPerc = pageMinRawPerc;
        out.cacheW0 = cacheW0;
        out.cacheMdcNelmts = cacheMdcNelmts;
        out.mdcConfig = mdcConfig;
        out.fileSpaceStrategy = fileSpaceStrategy;
        out.fileSpacePersist = fileSpacePersist;
        out.fileSpaceThreshold = fileSpaceThreshold;
        out.fileSpacePageSize = fileSpacePageSize;
        out.chunkOpts = chunkOpts;
        out.virtualView = virtualView;
        out.virtualPrintfGap = virtualPrintfGap;
        out.edcCheck = edcCheck;
        out.btreeRatioLeft = btreeRatioLeft;
        out.btreeRatioMiddle = btreeRatioMiddle;
        out.btreeRatioRight = btreeRatioRight;
        out.hyperVectorSize = hyperVectorSize;
        out.preserve = preserve;
        out.copyObjectFlags = copyObjectFlags;
        out.customProps.reserve(customProps.size());
        for (keel::usize i = 0; i < customProps.size(); ++i) {
            out.customProps.push_back(customProps[i].clone(alloc));
        }
        return out;
    }
};

struct H5IdPayload final : NativePayload {
    keel::i64 id = -1;
    keel::i32 userRefCount = 1;
    H5IdKind kind = H5IdKind::Invalid;
    bool typeLocked = false;
    bool isCommittedType = false;
    bool mdcFlushesDisabled = false;

    // Optional H5T bit-padding / normalization tags
    keel::u8 lsbPad = 0u;   // H5T_PAD_ZERO = 0
    keel::u8 msbPad = 0u;   // H5T_PAD_ZERO = 0
    keel::u8 inPad = 0u;    // H5T_PAD_ZERO = 0
    keel::u8 mantNorm = 0u; // H5T_NORM_IMPLIED = 0

    keel::Arc<SharedFileBox> fileBox;
    keel::String objPath;
    keel::hdf5::Group group;
    keel::hdf5::Dataset dataset;
    keel::hdf5::CommittedDatatype committedType;
    keel::hdf5::Datatype datatype;
    keel::hdf5::Dataspace dataspace;
    keel::hdf5::Attribute attribute;
    PropListBox plist;

    explicit H5IdPayload(keel::Allocator *alloc = nullptr) noexcept
        : objPath(alloc), datatype(alloc), dataspace(alloc), plist(alloc)
    {}

    ~H5IdPayload() noexcept override { closeNow(); }

    [[nodiscard]] bool isValid() const noexcept { return id > 0 && kind != H5IdKind::Invalid; }

    void closeNow() noexcept
    {
        if (!isValid()) return;
        if (fileBox) {
            fileBox->unregisterHandle(this);
        }
        switch (kind) {
            case H5IdKind::File:
                if (fileBox && fileBox->file.is_open()) {
                    keel::discard(fileBox->file.flush());
                    if (fileBox.use_count() == 1u) {
                        keel::discard(fileBox->file.close());
                    }
                }
                fileBox.reset();
                break;
            case H5IdKind::Group:
                group.close();
                fileBox.reset();
                break;
            case H5IdKind::Dataset:
                dataset.close();
                fileBox.reset();
                break;
            case H5IdKind::Datatype:
                committedType.close();
                fileBox.reset();
                break;
            case H5IdKind::Dataspace:
                break;
            case H5IdKind::Attr:
                attribute.close();
                fileBox.reset();
                break;
            case H5IdKind::PropList:
                break;
            case H5IdKind::Invalid:
                break;
        }
        id = -1;
        userRefCount = 0;
        kind = H5IdKind::Invalid;
    }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = alloc ? alloc : keel::default_allocator();
        auto p = keel::make_arc_in<H5IdPayload>(a, a);
        p->id = id;
        p->userRefCount = userRefCount;
        p->kind = kind;
        p->typeLocked = typeLocked;
        p->isCommittedType = isCommittedType;
        p->mdcFlushesDisabled = mdcFlushesDisabled;
        p->lsbPad = lsbPad;
        p->msbPad = msbPad;
        p->inPad = inPad;
        p->mantNorm = mantNorm;
        p->fileBox = fileBox;
        p->objPath = objPath.clone(a);
        p->datatype = datatype.clone(a);
        p->dataspace = dataspace.clone(a);
        p->plist = plist.clone(a);
        if (p->isValid() && p->fileBox) {
            p->fileBox->registerHandle(p.get());
        }
        return p;
    }

    keel::f64 asDouble() const override { return keel::as<keel::f64>(id); }

    keel::StringRef concreteClassName() const noexcept override { return "H5ML.id"; }
};

inline keel::i64 allocNextH5Id(H5IdKind kind) noexcept
{
    static keel::Atomic<keel::i64> sCounter{1000};
    const keel::i64 seq = sCounter.fetch_add(1, keel::MemoryOrder::Relaxed);
    return (keel::as<keel::i64>(keel::to_underlying(kind)) << 48) | seq;
}

inline Value wrapH5Payload(keel::Arc<H5IdPayload> payload, keel::Allocator *mr)
{
    if (payload && payload->id <= 0 && payload->kind != H5IdKind::Invalid) {
        payload->id = allocNextH5Id(payload->kind);
    }
    if (payload && payload->isValid() && payload->fileBox) {
        payload->fileBox->registerHandle(payload.get());
    }
    auto st = keel::make_arc_in<ObjectState>(mr, mr);
    st->className = keel::String("H5ML.id", mr);
    st->native = keel::move(payload);
    return numkit::objects::create("H5ML.id", keel::move(st), /*isHandle=*/true, mr);
}

inline H5IdPayload *tryGetH5Id(const Value &v) noexcept
{
    if (!v.isObject() || numkit::objects::classNameRef(v) != "H5ML.id") return nullptr;
    const ObjectState *st = numkit::objects::stateConst(v);
    if (!st || st->deleted || !st->native) return nullptr;
    return static_cast<H5IdPayload *>(st->native.get());
}

inline H5IdPayload &requireValidH5Id(const Value &v, keel::StringRef fnName,
                                     H5IdKind expected = H5IdKind::Invalid)
{
    H5IdPayload *p = tryGetH5Id(v);
    if (!p || !p->isValid()) {
        throwH5Error(fnName, "invalid or closed H5ML.id identifier", "invalidId");
    }
    if (expected != H5IdKind::Invalid && p->kind != expected) {
        throwH5Error(fnName, "unexpected HDF5 identifier type", "wrongIdType");
    }
    return *p;
}

Value reopenHandleForPayload(const H5IdPayload &src, keel::Allocator *mr);

keel::i64 resolveConstOrInt(const Value &v, keel::StringRef fnName);

keel::hdf5::Datatype resolveDatatypeArg(const Value &v, keel::Allocator *alloc, keel::StringRef fnName,
                                        bool *outIsMlDefault = nullptr);

keel::hdf5::Datatype toNativeDatatype(const keel::hdf5::Datatype &src, keel::Allocator *alloc);

inline bool isDefaultPlistArg(const Value &v, keel::StringRef fnName)
{
    if (tryGetH5Id(v) != nullptr) return false;
    return resolveConstOrInt(v, fnName) == kH5P_DEFAULT;
}

inline const PropListBox *resolveOptionalPlist(const Value &v, PListKind expectedCls, keel::StringRef fnName)
{
    if (isDefaultPlistArg(v, fnName)) return nullptr;
    const H5IdPayload &p = requireValidH5Id(v, fnName, H5IdKind::PropList);
    if (p.plist.cls != expectedCls) {
        throwH5Error(fnName, "wrong property list class", "wrongPlistClass");
    }
    return &p.plist;
}

void followActiveMountOnGroup(keel::Arc<SharedFileBox> &fbox, keel::hdf5::Group &grp);

keel::Pair<keel::Arc<SharedFileBox>, keel::hdf5::Group>
resolveGroupLocation(const Value &locVal, keel::StringRef fnName, keel::String *outBasePath = nullptr,
                     bool followMount = true);

struct ResolvedMountTarget {
    keel::Arc<SharedFileBox> fileBox;
    keel::hdf5::Group baseGroup;
    keel::String relPath;
    keel::String fullLogicalPath;

    explicit ResolvedMountTarget(keel::Allocator *alloc = nullptr) noexcept
        : relPath(alloc), fullLogicalPath(alloc) {}
};

ResolvedMountTarget resolveGroupAndRelPath(const Value &locVal, keel::StringRef rawPath, keel::StringRef fnName,
                                           bool followLeafMount, keel::Allocator *alloc = nullptr);

keel::hdf5::Addr extractPayloadObjectAddr(const H5IdPayload &p, keel::StringRef fnName);

keel::String joinH5ObjectPath(keel::StringRef basePath, keel::StringRef relPath, keel::Allocator *alloc);

Value buildDefaultMdcConfigStruct(keel::Allocator *mr);

keel::SmallArray<keel::u64, 8> extractH5DimsVec(const Value &v, keel::StringRef fnName, bool allowUnlimited,
                                                keel::Allocator *alloc = nullptr);

inline keel::hdf5::IndexField toIndexField(keel::i64 idxCode) noexcept
{
    return (idxCode == 1) ? keel::hdf5::IndexField::CreationOrder : keel::hdf5::IndexField::Name;
}

inline keel::hdf5::IterOrder toIterOrder(keel::i64 ordCode) noexcept
{
    if (ordCode == 1) return keel::hdf5::IterOrder::Decreasing;
    if (ordCode == 2) return keel::hdf5::IterOrder::Native;
    return keel::hdf5::IterOrder::Increasing;
}

void stripTrailingTextEncoding(keel::ArrayRef<Value> &args, keel::usize minBaseArgs, keel::StringRef fnName);

Value wrapOpenedObjectAtAddr(keel::Arc<SharedFileBox> fbox, keel::hdf5::Addr addr, keel::String objPath,
                             keel::Allocator *mr, keel::StringRef fnName);

inline void checkH5Nargin(keel::usize n, keel::usize minArgs, keel::usize maxArgs, keel::StringRef fnName)
{
    if (n < minArgs || n > maxArgs) {
        throwH5Error(fnName, keel::format("expected {}..{} input arguments, got {}", minArgs, maxArgs, n), "wrongNumArgs");
    }
}

void encodeValueForWrite(const Value &data, const keel::hdf5::Datatype &targetDt, keel::usize numel,
                         keel::Array<keel::u8> &outRaw, keel::Allocator *mr, keel::StringRef fnName);

struct CopiedAddrEntry {
    keel::hdf5::Addr srcAddr = keel::hdf5::kUndefAddr;
    keel::hdf5::Group dstParent;
    keel::String dstName;

    explicit CopiedAddrEntry(keel::Allocator *alloc = nullptr) noexcept : dstName(alloc) {}
};

void copyObjectAtAddr(keel::hdf5::File &srcFile, keel::hdf5::Addr srcAddr, keel::hdf5::File &dstFile,
                      keel::hdf5::Group &dstParent, keel::StringRef dstName, const keel::hdf5::LinkCreateProps &lcpl,
                      keel::u32 copyFlags, keel::Array<CopiedAddrEntry> &copied, keel::Allocator *mr,
                      keel::StringRef fnName);

} // namespace numkit::hdf5::low
