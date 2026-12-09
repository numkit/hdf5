// src/hdf5_low_registry.hpp
//
// Low-level HDF5 handle/property enums, symbolic constant table,
// and package registration declarations for `numkit::hdf5::low`.
#pragma once

#include "hdf5_vfs.hpp"

namespace numkit::hdf5::low {

enum class H5IdKind : keel::u8 {
    Invalid = 0,
    File = 1,
    Group = 2,
    Datatype = 3,
    Dataspace = 4,
    Dataset = 5,
    Attr = 6,
    PropList = 7,
};

enum class PListKind : keel::u8 {
    FileCreate = 0,
    FileAccess = 1,
    GroupCreate = 2,
    LinkCreate = 3,
    LinkAccess = 4,
    DatasetCreate = 5,
    DatasetAccess = 6,
    DatasetXfer = 7,
    AttributeCreate = 8,
    ObjectCopy = 9,
    DatatypeCreate = 10,
};

struct H5ConstEntry {
    keel::StringRef name;
    keel::i64 value;
};

inline constexpr keel::i64 kH5P_DEFAULT          = 0;
inline constexpr keel::i64 kH5S_ALL              = 0;
inline constexpr keel::i64 kH5ML_DEFAULT         = -100;
inline constexpr keel::i64 kH5S_UNLIMITED        = -1;

inline constexpr keel::i64 kH5T_IEEE_F64LE       = -1001;
inline constexpr keel::i64 kH5T_IEEE_F64BE       = -1002;
inline constexpr keel::i64 kH5T_IEEE_F32LE       = -1003;
inline constexpr keel::i64 kH5T_IEEE_F32BE       = -1004;
inline constexpr keel::i64 kH5T_IEEE_F16LE       = -1005;
inline constexpr keel::i64 kH5T_IEEE_F16BE       = -1006;
inline constexpr keel::i64 kH5T_STD_I8LE         = -1010;
inline constexpr keel::i64 kH5T_STD_I8BE         = -1011;
inline constexpr keel::i64 kH5T_STD_U8LE         = -1012;
inline constexpr keel::i64 kH5T_STD_U8BE         = -1013;
inline constexpr keel::i64 kH5T_STD_I16LE        = -1014;
inline constexpr keel::i64 kH5T_STD_I16BE        = -1015;
inline constexpr keel::i64 kH5T_STD_U16LE        = -1016;
inline constexpr keel::i64 kH5T_STD_U16BE        = -1017;
inline constexpr keel::i64 kH5T_STD_I32LE        = -1018;
inline constexpr keel::i64 kH5T_STD_I32BE        = -1019;
inline constexpr keel::i64 kH5T_STD_U32LE        = -1020;
inline constexpr keel::i64 kH5T_STD_U32BE        = -1021;
inline constexpr keel::i64 kH5T_STD_I64LE        = -1022;
inline constexpr keel::i64 kH5T_STD_I64BE        = -1023;
inline constexpr keel::i64 kH5T_STD_U64LE        = -1024;
inline constexpr keel::i64 kH5T_STD_U64BE        = -1025;
inline constexpr keel::i64 kH5T_C_S1             = -1030;
inline constexpr keel::i64 kH5T_STD_REF_OBJ      = -1031;
inline constexpr keel::i64 kH5T_STD_REF_DSETREG  = -1032;
inline constexpr keel::i64 kH5T_STD_B8LE         = -1033;
inline constexpr keel::i64 kH5T_STD_B16LE        = -1034;
inline constexpr keel::i64 kH5T_STD_B32LE        = -1035;
inline constexpr keel::i64 kH5T_STD_B64LE        = -1036;
inline constexpr keel::i64 kH5T_VARIABLE         = -1;

inline constexpr keel::i64 kH5P_ROOT             = -1999;
inline constexpr keel::i64 kH5P_FILE_CREATE      = -2000;
inline constexpr keel::i64 kH5P_FILE_ACCESS      = -2001;
inline constexpr keel::i64 kH5P_GROUP_CREATE     = -2002;
inline constexpr keel::i64 kH5P_LINK_CREATE      = -2003;
inline constexpr keel::i64 kH5P_LINK_ACCESS      = -2004;
inline constexpr keel::i64 kH5P_DATASET_CREATE   = -2005;
inline constexpr keel::i64 kH5P_DATASET_ACCESS   = -2006;
inline constexpr keel::i64 kH5P_DATASET_XFER     = -2007;
inline constexpr keel::i64 kH5P_ATTRIBUTE_CREATE = -2008;
inline constexpr keel::i64 kH5P_OBJECT_COPY      = -2009;
inline constexpr keel::i64 kH5P_DATATYPE_CREATE  = -2010;
inline constexpr keel::i64 kH5P_OBJECT_CREATE    = -2011;
inline constexpr keel::i64 kH5P_FILE_MOUNT       = -2012;
inline constexpr keel::i64 kH5P_GROUP_ACCESS     = -2013;
inline constexpr keel::i64 kH5P_DATATYPE_ACCESS  = -2014;
inline constexpr keel::i64 kH5P_STRING_CREATE    = -2015;

inline keel::ArrayRef<const H5ConstEntry> allH5Constants() noexcept
{
    static constexpr H5ConstEntry kTable[] = {
        {"H5F_ACC_RDONLY", 0},
        {"H5F_ACC_RDWR", 1},
        {"H5F_ACC_TRUNC", 2},
        {"H5F_ACC_EXCL", 4},
        {"H5F_ACC_SWMR_WRITE", 32},
        {"H5F_ACC_SWMR_READ", 64},
        {"H5F_ACC_DEFAULT", 0},
        {"H5F_SCOPE_LOCAL", 0},
        {"H5F_SCOPE_GLOBAL", 1},
        {"H5F_CLOSE_DEFAULT", 0},
        {"H5F_CLOSE_WEAK", 1},
        {"H5F_CLOSE_SEMI", 2},
        {"H5F_CLOSE_STRONG", 3},
        {"H5F_FSPACE_STRATEGY_FSM_AGGR", 0},
        {"H5F_FSPACE_STRATEGY_PAGE", 1},
        {"H5F_FSPACE_STRATEGY_AGGR", 2},
        {"H5F_FSPACE_STRATEGY_NONE", 3},
        {"H5F_OBJ_FILE", 0x0001},
        {"H5F_OBJ_DATASET", 0x0002},
        {"H5F_OBJ_GROUP", 0x0004},
        {"H5F_OBJ_DATATYPE", 0x0008},
        {"H5F_OBJ_ATTR", 0x0010},
        {"H5F_OBJ_ALL", 0x001F},
        {"H5F_OBJ_LOCAL", 0x0020},
        {"H5F_UNLIMITED", -1},
        {"H5F_LIBVER_EARLIEST", 0},
        {"H5F_LIBVER_V18", 1},
        {"H5F_LIBVER_V110", 2},
        {"H5F_LIBVER_V112", 3},
        {"H5F_LIBVER_V114", 4},
        {"H5F_LIBVER_LATEST", 4},
        {"H5FD_MEM_DEFAULT", 0},
        {"H5FD_MEM_SUPER", 1},
        {"H5FD_MEM_BTREE", 2},
        {"H5FD_MEM_DRAW", 3},
        {"H5FD_MEM_GHEAP", 4},
        {"H5FD_MEM_LHEAP", 5},
        {"H5FD_MEM_OHDR", 6},
        {"H5FD_SEC2", 0},
        {"H5FD_STDIO", 1},
        {"H5FD_CORE", 2},
        {"H5FD_FAMILY", 3},
        {"H5FD_MULTI", 4},
        {"H5FD_SPLIT", 5},
        {"H5FD_LOG", 6},
        {"H5P_DEFAULT", kH5P_DEFAULT},
        {"H5ML_DEFAULT", kH5ML_DEFAULT},
        {"H5P_ROOT", kH5P_ROOT},
        {"H5P_OBJECT_CREATE", kH5P_OBJECT_CREATE},
        {"H5P_FILE_CREATE", kH5P_FILE_CREATE},
        {"H5P_FILE_ACCESS", kH5P_FILE_ACCESS},
        {"H5P_GROUP_CREATE", kH5P_GROUP_CREATE},
        {"H5P_GROUP_ACCESS", kH5P_GROUP_ACCESS},
        {"H5P_LINK_CREATE", kH5P_LINK_CREATE},
        {"H5P_LINK_ACCESS", kH5P_LINK_ACCESS},
        {"H5P_DATASET_CREATE", kH5P_DATASET_CREATE},
        {"H5P_DATASET_ACCESS", kH5P_DATASET_ACCESS},
        {"H5P_DATASET_XFER", kH5P_DATASET_XFER},
        {"H5P_ATTRIBUTE_CREATE", kH5P_ATTRIBUTE_CREATE},
        {"H5P_OBJECT_COPY", kH5P_OBJECT_COPY},
        {"H5P_DATATYPE_CREATE", kH5P_DATATYPE_CREATE},
        {"H5P_DATATYPE_ACCESS", kH5P_DATATYPE_ACCESS},
        {"H5P_STRING_CREATE", kH5P_STRING_CREATE},
        {"H5P_FILE_MOUNT", kH5P_FILE_MOUNT},
        {"H5P_CRT_ORDER_TRACKED", 0x0001},
        {"H5P_CRT_ORDER_INDEXED", 0x0002},
        {"H5S_ALL", kH5S_ALL},
        {"H5S_UNLIMITED", kH5S_UNLIMITED},
        {"H5S_SCALAR", 0},
        {"H5S_SIMPLE", 1},
        {"H5S_NULL", 2},
        {"H5S_NO_CLASS", -1},
        {"H5S_SEL_NONE", 0},
        {"H5S_SEL_POINTS", 1},
        {"H5S_SEL_HYPERSLABS", 2},
        {"H5S_SEL_ALL", 3},
        {"H5S_SELECT_SET", 0},
        {"H5S_SELECT_OR", 1},
        {"H5S_SELECT_AND", 2},
        {"H5S_SELECT_XOR", 3},
        {"H5S_SELECT_NOTB", 4},
        {"H5S_SELECT_NOTA", 5},
        {"H5S_SELECT_APPEND", 6},
        {"H5S_SELECT_PREPEND", 7},
        {"H5D_COMPACT", 0},
        {"H5D_CONTIGUOUS", 1},
        {"H5D_CHUNKED", 2},
        {"H5D_VIRTUAL", 3},
        {"H5D_ALLOC_TIME_DEFAULT", 0},
        {"H5D_ALLOC_TIME_EARLY", 1},
        {"H5D_ALLOC_TIME_LATE", 2},
        {"H5D_ALLOC_TIME_INCR", 3},
        {"H5D_FILL_TIME_ALLOC", 0},
        {"H5D_FILL_TIME_NEVER", 1},
        {"H5D_FILL_TIME_IFSET", 2},
        {"H5D_FILL_VALUE_UNDEFINED", 0},
        {"H5D_FILL_VALUE_DEFAULT", 1},
        {"H5D_FILL_VALUE_USER_DEFINED", 2},
        {"H5D_SPACE_STATUS_NOT_ALLOCATED", 0},
        {"H5D_SPACE_STATUS_PART_ALLOCATED", 1},
        {"H5D_SPACE_STATUS_ALLOCATED", 2},
        {"H5D_VDS_FIRST_MISSING", 0},
        {"H5D_VDS_LAST_AVAILABLE", 1},
        {"H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS", 0x0002},
        {"H5T_NO_CLASS", -1},
        {"H5T_INTEGER", 0},
        {"H5T_FLOAT", 1},
        {"H5T_TIME", 2},
        {"H5T_STRING", 3},
        {"H5T_BITFIELD", 4},
        {"H5T_OPAQUE", 5},
        {"H5T_COMPOUND", 6},
        {"H5T_REFERENCE", 7},
        {"H5T_ENUM", 8},
        {"H5T_VLEN", 9},
        {"H5T_ARRAY", 10},
        {"H5T_ORDER_LE", 0},
        {"H5T_ORDER_BE", 1},
        {"H5T_ORDER_VAX", 2},
        {"H5T_SGN_NONE", 0},
        {"H5T_SGN_2", 1},
        {"H5T_PAD_ZERO", 0},
        {"H5T_PAD_ONE", 1},
        {"H5T_PAD_BACKGROUND", 2},
        {"H5T_NORM_IMPLIED", 0},
        {"H5T_NORM_MSBSET", 1},
        {"H5T_NORM_NONE", 2},
        {"H5T_STR_NULLTERM", 0},
        {"H5T_STR_NULLPAD", 1},
        {"H5T_STR_SPACEPAD", 2},
        {"H5T_CSET_ASCII", 0},
        {"H5T_CSET_UTF8", 1},
        {"H5T_VARIABLE", kH5T_VARIABLE},
        {"H5T_DIR_DEFAULT", 0},
        {"H5T_DIR_ASCEND", 1},
        {"H5T_DIR_DESCEND", 2},
        {"H5T_IEEE_F64LE", kH5T_IEEE_F64LE},
        {"H5T_IEEE_F64BE", kH5T_IEEE_F64BE},
        {"H5T_IEEE_F32LE", kH5T_IEEE_F32LE},
        {"H5T_IEEE_F32BE", kH5T_IEEE_F32BE},
        {"H5T_IEEE_F16LE", kH5T_IEEE_F16LE},
        {"H5T_IEEE_F16BE", kH5T_IEEE_F16BE},
        {"H5T_NATIVE_DOUBLE", kH5T_IEEE_F64LE},
        {"H5T_NATIVE_FLOAT", kH5T_IEEE_F32LE},
        {"H5T_STD_I8LE", kH5T_STD_I8LE},
        {"H5T_STD_I8BE", kH5T_STD_I8BE},
        {"H5T_STD_U8LE", kH5T_STD_U8LE},
        {"H5T_STD_U8BE", kH5T_STD_U8BE},
        {"H5T_STD_I16LE", kH5T_STD_I16LE},
        {"H5T_STD_I16BE", kH5T_STD_I16BE},
        {"H5T_STD_U16LE", kH5T_STD_U16LE},
        {"H5T_STD_U16BE", kH5T_STD_U16BE},
        {"H5T_STD_I32LE", kH5T_STD_I32LE},
        {"H5T_STD_I32BE", kH5T_STD_I32BE},
        {"H5T_STD_U32LE", kH5T_STD_U32LE},
        {"H5T_STD_U32BE", kH5T_STD_U32BE},
        {"H5T_STD_I64LE", kH5T_STD_I64LE},
        {"H5T_STD_I64BE", kH5T_STD_I64BE},
        {"H5T_STD_U64LE", kH5T_STD_U64LE},
        {"H5T_STD_U64BE", kH5T_STD_U64BE},
        {"H5T_NATIVE_SCHAR", kH5T_STD_I8LE},
        {"H5T_NATIVE_CHAR", kH5T_STD_I8LE},
        {"H5T_NATIVE_UCHAR", kH5T_STD_U8LE},
        {"H5T_NATIVE_SHORT", kH5T_STD_I16LE},
        {"H5T_NATIVE_USHORT", kH5T_STD_U16LE},
        {"H5T_NATIVE_INT", kH5T_STD_I32LE},
        {"H5T_NATIVE_UINT", kH5T_STD_U32LE},
        {"H5T_NATIVE_INT8", kH5T_STD_I8LE},
        {"H5T_NATIVE_UINT8", kH5T_STD_U8LE},
        {"H5T_NATIVE_INT16", kH5T_STD_I16LE},
        {"H5T_NATIVE_UINT16", kH5T_STD_U16LE},
        {"H5T_NATIVE_INT32", kH5T_STD_I32LE},
        {"H5T_NATIVE_UINT32", kH5T_STD_U32LE},
        {"H5T_NATIVE_INT64", kH5T_STD_I64LE},
        {"H5T_NATIVE_UINT64", kH5T_STD_U64LE},
        {"H5T_NATIVE_LONG", kH5T_STD_I64LE},
        {"H5T_NATIVE_ULONG", kH5T_STD_U64LE},
        {"H5T_NATIVE_LLONG", kH5T_STD_I64LE},
        {"H5T_NATIVE_ULLONG", kH5T_STD_U64LE},
        {"H5T_C_S1", kH5T_C_S1},
        {"H5T_STD_REF_OBJ", kH5T_STD_REF_OBJ},
        {"H5T_STD_REF_DSETREG", kH5T_STD_REF_DSETREG},
        {"H5T_STD_B8LE", kH5T_STD_B8LE},
        {"H5T_STD_B16LE", kH5T_STD_B16LE},
        {"H5T_STD_B32LE", kH5T_STD_B32LE},
        {"H5T_STD_B64LE", kH5T_STD_B64LE},
        {"H5T_NATIVE_B8", kH5T_STD_B8LE},
        {"H5T_NATIVE_B16", kH5T_STD_B16LE},
        {"H5T_NATIVE_B32", kH5T_STD_B32LE},
        {"H5T_NATIVE_B64", kH5T_STD_B64LE},
        {"H5I_BADID", -1},
        {"H5I_FILE", 1},
        {"H5I_GROUP", 2},
        {"H5I_DATATYPE", 3},
        {"H5I_DATASPACE", 4},
        {"H5I_DATASET", 5},
        {"H5I_ATTR", 6},
        {"H5I_GENPROP_CLS", 9},
        {"H5I_GENPROP_LST", 10},
        {"H5G_SAME_LOC", 0},
        {"H5G_GROUP", 0},
        {"H5G_DATASET", 1},
        {"H5G_TYPE", 2},
        {"H5G_LINK", 3},
        {"H5G_LINK_HARD", 0},
        {"H5G_LINK_SOFT", 1},
        {"H5O_TYPE_UNKNOWN", -1},
        {"H5O_TYPE_GROUP", 0},
        {"H5O_TYPE_DATASET", 1},
        {"H5O_TYPE_NAMED_DATATYPE", 2},
        {"H5O_INFO_BASIC", 0x0001},
        {"H5O_INFO_TIME", 0x0002},
        {"H5O_INFO_NUM_ATTRS", 0x0004},
        {"H5O_INFO_HDR", 0x0008},
        {"H5O_INFO_META_SIZE", 0x0010},
        {"H5O_INFO_ALL", 0x001F},
        {"H5O_COPY_SHALLOW_HIERARCHY_FLAG", 0x0001},
        {"H5O_COPY_EXPAND_SOFT_LINK_FLAG", 0x0002},
        {"H5O_COPY_EXPAND_EXT_LINK_FLAG", 0x0004},
        {"H5O_COPY_EXPAND_REFERENCE_FLAG", 0x0008},
        {"H5O_COPY_WITHOUT_ATTR_FLAG", 0x0010},
        {"H5O_COPY_PRESERVE_NULL_FLAG", 0x0020},
        {"H5L_TYPE_HARD", 0},
        {"H5L_TYPE_SOFT", 1},
        {"H5L_TYPE_EXTERNAL", 64},
        {"H5L_SAME_LOC", 0},
        {"H5R_OBJECT", 0},
        {"H5R_DATASET_REGION", 1},
        {"H5_INDEX_NAME", 0},
        {"H5_INDEX_CRT_ORDER", 1},
        {"H5_ITER_INC", 0},
        {"H5_ITER_DEC", 1},
        {"H5_ITER_NATIVE", 2},
        {"H5Z_DISABLE_EDC", 0},
        {"H5Z_ENABLE_EDC", 1},
        {"H5Z_FLAG_OPTIONAL", 0x0001},
        {"H5Z_FLAG_MANDATORY", 0x0000},
        {"H5Z_FILTER_ALL", 0},
        {"H5Z_FILTER_DEFLATE", 1},
        {"H5Z_FILTER_SHUFFLE", 2},
        {"H5Z_FILTER_FLETCHER32", 3},
        {"H5Z_FILTER_SZIP", 4},
        {"H5Z_FILTER_NBIT", 5},
        {"H5Z_FILTER_SCALEOFFSET", 6},
        {"H5_SZIP_ALLOW_K13_OPTION_MASK", 1},
        {"H5_SZIP_CHIP_OPTION_MASK", 2},
        {"H5_SZIP_EC_OPTION_MASK", 4},
        {"H5_SZIP_NN_OPTION_MASK", 32},
        {"H5Z_SO_FLOAT_DSCALE", 0},
        {"H5Z_SO_FLOAT_ESCALE", 1},
        {"H5Z_SO_INT", 2},
        {"H5Z_FILTER_CONFIG_ENCODE_ENABLED", 0x0001},
        {"H5Z_FILTER_CONFIG_DECODE_ENABLED", 0x0002},
        {"H5E_WALK_UPWARD", 0},
        {"H5E_WALK_DOWNWARD", 1},
        {"H5AC_METADATA_WRITE_STRATEGY__PROCESS_0_ONLY", 0},
        {"H5AC_METADATA_WRITE_STRATEGY__DISTRIBUTED", 1},
    };
    return keel::ArrayRef<const H5ConstEntry>(kTable, sizeof(kTable) / sizeof(kTable[0]));
}

inline keel::Optional<keel::i64> lookupH5Constant(keel::StringRef name) noexcept
{
    const auto tbl = allH5Constants();
    for (keel::usize i = 0; i < tbl.size(); ++i) {
        if (tbl[i].name == name) return tbl[i].value;
    }
    return keel::kNullOpt;
}

void registerHdf5LowLevel(PluginContext &ctx);
void registerHdf5LowH5f(PluginContext &ctx);
void registerHdf5LowH5g(PluginContext &ctx);
void registerHdf5LowH5d(PluginContext &ctx);
void registerHdf5LowH5a(PluginContext &ctx);
void registerHdf5LowH5s(PluginContext &ctx);
void registerHdf5LowH5t(PluginContext &ctx);
void registerHdf5LowH5tCompound(PluginContext &ctx);
void registerHdf5LowH5l(PluginContext &ctx);
void registerHdf5LowH5o(PluginContext &ctx);
void registerHdf5LowPlist(PluginContext &ctx);
void registerHdf5LowPlistDcpl(PluginContext &ctx);
void registerHdf5LowPlistExt(PluginContext &ctx);
void registerHdf5LowRefsDs(PluginContext &ctx);

} // namespace numkit::hdf5::low
