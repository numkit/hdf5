// src/hdf5_low_core.cpp
//
// Low-level HDF5 packages (Core):
// `H5ML.id` handle class, `H5ML`, `H5`, `H5I`, `H5E`, `H5Z`,
// shared low-level resolution helpers, and `registerHdf5LowLevel(PluginContext &)`.

#include "hdf5_low_helpers.hpp"
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::hdf5::low {

Value reopenHandleForPayload(const H5IdPayload &src, keel::Allocator *mr)
{
    auto p = keel::make_arc_in<H5IdPayload>(mr, mr);
    p->kind = src.kind;
    p->typeLocked = src.typeLocked;
    p->isCommittedType = src.isCommittedType;
    p->mdcFlushesDisabled = src.mdcFlushesDisabled;
    p->fileBox = src.fileBox;
    p->objPath = src.objPath.clone(mr);
    if (src.fileBox && src.fileBox->file.is_open()) {
        if (src.kind == H5IdKind::Group && src.group.is_valid()) {
            if (auto g = src.fileBox->file.deref_group(keel::hdf5::ObjectRef{src.group.addr()}); g.is_ok()) {
                p->group = keel::move(*g);
            }
        } else if (src.kind == H5IdKind::Dataset && src.dataset.is_valid()) {
            if (auto d = src.fileBox->file.deref_dataset(keel::hdf5::ObjectRef{src.dataset.addr()}); d.is_ok()) {
                p->dataset = keel::move(*d);
            }
        } else if (src.kind == H5IdKind::Datatype && src.isCommittedType && src.committedType.is_valid()) {
            if (auto t = src.fileBox->file.deref_datatype(keel::hdf5::ObjectRef{src.committedType.addr()}); t.is_ok()) {
                p->committedType = keel::move(*t);
                p->datatype = src.datatype.clone(mr);
            }
        } else if (src.kind == H5IdKind::Attr && src.attribute.is_valid()) {
            const keel::hdf5::Addr owner = src.attribute.owner_addr();
            if (auto oi = src.fileBox->file.deref_info(keel::hdf5::ObjectRef{owner}); oi.is_ok()) {
                if (oi->type == keel::hdf5::ObjectType::Group) {
                    if (auto g = src.fileBox->file.deref_group(keel::hdf5::ObjectRef{owner}); g.is_ok()) {
                        if (auto a = g->open_attribute(src.attribute.name(), mr); a.is_ok()) p->attribute = keel::move(*a);
                    }
                } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
                    if (auto d = src.fileBox->file.deref_dataset(keel::hdf5::ObjectRef{owner}); d.is_ok()) {
                        if (auto a = d->open_attribute(src.attribute.name(), mr); a.is_ok()) p->attribute = keel::move(*a);
                    }
                } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
                    if (auto t = src.fileBox->file.deref_datatype(keel::hdf5::ObjectRef{owner}); t.is_ok()) {
                        if (auto a = t->open_attribute(src.attribute.name(), mr); a.is_ok()) p->attribute = keel::move(*a);
                    }
                }
            }
        }
    }
    return wrapH5Payload(keel::move(p), mr);
}

keel::i64 resolveConstOrInt(const Value &v, keel::StringRef fnName)
{
    if (v.type() == ValueType::CHAR || (v.type() == ValueType::STRING && v.numel() == 1u)) {
        const keel::String s = requireScalarText(v, fnName, "constant");
        const auto c = lookupH5Constant(s.as_ref());
        if (!c.has_value()) {
            throwH5Error(fnName, keel::format("unrecognized HDF5 constant '{}'", s.as_ref()), "unknownConstant");
        }
        return *c;
    }
    if (const H5IdPayload *p = tryGetH5Id(v)) {
        return p->id;
    }
    if (v.isNumeric() && v.numel() == 1u) {
        const keel::f64 d = v.toScalar();
        if (!keel::is_finite(d)) return -1;
        return keel::as<keel::i64>(d);
    }
    throwH5Error(fnName, "expected HDF5 constant name or numeric value", "badConstant");
}

keel::hdf5::Datatype resolveDatatypeArg(const Value &v, keel::Allocator *alloc, keel::StringRef fnName,
                                        bool *outIsMlDefault)
{
    using namespace keel::hdf5;
    if (outIsMlDefault) *outIsMlDefault = false;

    if (const H5IdPayload *p = tryGetH5Id(v)) {
        if (!p->isValid() || p->kind != H5IdKind::Datatype) {
            throwH5Error(fnName, "expected a valid H5T datatype identifier", "badTypeId");
        }
        return p->datatype.clone(alloc);
    }

    const keel::i64 code = resolveConstOrInt(v, fnName);
    if (code == kH5ML_DEFAULT) {
        if (outIsMlDefault) {
            *outIsMlDefault = true;
            return Datatype::float64(native_endian(), alloc);
        }
        throwH5Error(fnName, "'H5ML_DEFAULT' is only valid as a memory datatype in H5D/H5A read/write",
                     "badDefaultType");
    }

    switch (code) {
        case kH5T_IEEE_F64LE:      return Datatype::float64(Endian::Little, alloc);
        case kH5T_IEEE_F64BE:      return Datatype::float64(Endian::Big, alloc);
        case kH5T_IEEE_F32LE:      return Datatype::float32(Endian::Little, alloc);
        case kH5T_IEEE_F32BE:      return Datatype::float32(Endian::Big, alloc);
        case kH5T_IEEE_F16LE:      return Datatype::float16(Endian::Little, alloc);
        case kH5T_IEEE_F16BE:      return Datatype::float16(Endian::Big, alloc);
        case kH5T_STD_I8LE:
        case kH5T_STD_I8BE:        return Datatype::int8(alloc);
        case kH5T_STD_U8LE:
        case kH5T_STD_U8BE:        return Datatype::uint8(alloc);
        case kH5T_STD_I16LE:       return Datatype::int16(Endian::Little, alloc);
        case kH5T_STD_I16BE:       return Datatype::int16(Endian::Big, alloc);
        case kH5T_STD_U16LE:       return Datatype::uint16(Endian::Little, alloc);
        case kH5T_STD_U16BE:       return Datatype::uint16(Endian::Big, alloc);
        case kH5T_STD_I32LE:       return Datatype::int32(Endian::Little, alloc);
        case kH5T_STD_I32BE:       return Datatype::int32(Endian::Big, alloc);
        case kH5T_STD_U32LE:       return Datatype::uint32(Endian::Little, alloc);
        case kH5T_STD_U32BE:       return Datatype::uint32(Endian::Big, alloc);
        case kH5T_STD_I64LE:       return Datatype::int64(Endian::Little, alloc);
        case kH5T_STD_I64BE:       return Datatype::int64(Endian::Big, alloc);
        case kH5T_STD_U64LE:       return Datatype::uint64(Endian::Little, alloc);
        case kH5T_STD_U64BE:       return Datatype::uint64(Endian::Big, alloc);
        case kH5T_C_S1:            return Datatype::fixed_string(1u, CharEncoding::Ascii, StringPad::NullTerm, alloc);
        case kH5T_STD_REF_OBJ:     return Datatype::object_ref(alloc);
        case kH5T_STD_REF_DSETREG: return Datatype::region_ref(alloc);
        case kH5T_STD_B8LE:        return Datatype::bitfield(1u, Endian::Little, alloc);
        case kH5T_STD_B16LE:       return Datatype::bitfield(2u, Endian::Little, alloc);
        case kH5T_STD_B32LE:       return Datatype::bitfield(4u, Endian::Little, alloc);
        case kH5T_STD_B64LE:       return Datatype::bitfield(8u, Endian::Little, alloc);
        default: break;
    }
    throwH5Error(fnName, "invalid HDF5 datatype identifier or constant", "badDatatype");
}

keel::hdf5::Datatype toNativeDatatype(const keel::hdf5::Datatype &src, keel::Allocator *alloc)
{
    using namespace keel::hdf5;
    Datatype out = src.clone(alloc);
    out.fixed.endian = native_endian();
    out.flt.endian = native_endian();
    out.fixed.bit_offset = 0u;
    out.flt.bit_offset = 0u;
    if (out.base_type) {
        auto nb = toNativeDatatype(*out.base_type, alloc);
        *out.base_type = keel::move(nb);
    }
    for (keel::usize i = 0; i < out.members.size(); ++i) {
        if (out.members[i].type) {
            auto nm = toNativeDatatype(*out.members[i].type, alloc);
            *out.members[i].type = keel::move(nm);
        }
    }
    return out;
}

keel::SmallArray<keel::u64, 8> extractH5DimsVec(const Value &v, keel::StringRef fnName, bool allowUnlimited,
                                                keel::Allocator *alloc)
{
    if (!v.isNumeric()) {
        throwH5Error(fnName, "dimensions argument must be numeric", "badDims");
    }
    keel::SmallArray<keel::u64, 8> out(alloc);
    out.resize(v.numel());
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const auto vd = numkit::coerce::viewDouble(v, scratch);
    for (keel::usize i = 0; i < v.numel(); ++i) {
        const keel::f64 d = vd[i];
        if (keel::is_nan(d)) throwH5Error(fnName, "dimension cannot be NaN", "nanDim");
        if (!keel::is_finite(d) || d < 0.0) {
            if (!allowUnlimited) {
                throwH5Error(fnName, "dimension must be a non-negative integer", "negativeDim");
            }
            out[i] = keel::hdf5::kUnlimitedDim;
        } else {
            out[i] = keel::as<keel::u64>(d);
        }
    }
    return out;
}

void stripTrailingTextEncoding(keel::ArrayRef<Value> &args, keel::usize minBaseArgs, keel::StringRef fnName)
{
    if (args.size() >= minBaseArgs + 2u) {
        const Value &kVal = args[args.size() - 2u];
        if ((kVal.type() == ValueType::CHAR || (kVal.type() == ValueType::STRING && kVal.numel() == 1u))
            && tryGetH5Id(kVal) == nullptr) {
            const keel::String k = detail::requireScalarText(kVal, fnName, "option");
            if (k.equals_ignore_ascii_case("TextEncoding")) {
                const keel::String enc = detail::requireScalarText(args[args.size() - 1u], fnName, "TextEncoding");
                if (!enc.is_one_of_ignore_ascii_case({"UTF-8", "system"})) {
                    detail::throwH5Error(fnName, "TextEncoding must be 'UTF-8' or 'system'", "badTextEncoding");
                }
                args = keel::ArrayRef<Value>(args.data(), args.size() - 2u);
            }
        }
    }
}

namespace {

void registerH5MlIdClass(PluginContext &ctx)
{
    if (ctx.findClass("H5ML.id") != nullptr)
        return;
    auto *mr = ctx.allocator();
    BuiltinClass cls;
    cls.name = keel::String("H5ML.id", mr);
    cls.isHandle = true;
    cls.propNames.push_back(keel::String("identifier", mr));

    PropMeta pm;
    pm.name = keel::String("identifier", mr);
    pm.setAccess = keel::String("private", mr);
    cls.propMeta.push_back(keel::move(pm));

    cls.construct = [](keel::ArrayRef<Value> args, CallContext &callCtx) -> Value {
        auto *a = callCtx.engine->allocator();
        auto p = keel::make_arc_in<H5IdPayload>(a, a);
        if (!args.empty() && args[0].isNumeric() && args[0].numel() == 1u) {
            p->id = keel::as<keel::i64>(args[0].toScalar());
        }
        return wrapH5Payload(keel::move(p), a);
    };

    cls.propGet = [](const Value &self, keel::StringRef prop, Value &out, CallContext &callCtx) -> bool {
        if (prop != "identifier") return false;
        const H5IdPayload *p = tryGetH5Id(self);
        out = Value::scalar(keel::as<keel::f64>(p ? p->id : -1), callCtx.engine->allocator());
        return true;
    };

    cls.dispText = [](const Value &self) -> keel::String {
        const H5IdPayload *p = tryGetH5Id(self);
        return keel::String::from(keel::format("  H5ML.id with properties:\n\n    identifier: {}\n", p ? p->id : -1));
    };

    cls.methods.put(keel::String("close", mr),
                    [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext &) {
                        if (H5IdPayload *p = tryGetH5Id(self)) {
                            p->closeNow();
                        }
                    });
    cls.methods.put(keel::String("double", mr),
                    [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &callCtx) {
                        const H5IdPayload *p = tryGetH5Id(self);
                        outs[0] = Value::scalar(keel::as<keel::f64>(p ? p->id : -1), callCtx.engine->allocator());
                    });

    auto eqOp = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                   CallContext &callCtx) {
        const H5IdPayload *a = tryGetH5Id(self);
        const keel::i64 idA = a ? a->id : -1;
        keel::i64 idB = -1;
        if (!args.empty()) {
            if (const H5IdPayload *b = tryGetH5Id(args[0])) idB = b->id;
            else if (args[0].isNumeric() && args[0].numel() == 1u) idB = keel::as<keel::i64>(args[0].toScalar());
        }
        outs[0] = Value::logicalScalar(idA == idB, callCtx.engine->allocator());
    };
    auto neOp = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                   CallContext &callCtx) {
        const H5IdPayload *a = tryGetH5Id(self);
        const keel::i64 idA = a ? a->id : -1;
        keel::i64 idB = -1;
        if (!args.empty()) {
            if (const H5IdPayload *b = tryGetH5Id(args[0])) idB = b->id;
            else if (args[0].isNumeric() && args[0].numel() == 1u) idB = keel::as<keel::i64>(args[0].toScalar());
        }
        outs[0] = Value::logicalScalar(idA != idB, callCtx.engine->allocator());
    };
    cls.ops.put(keel::String("==", mr), eqOp);
    cls.ops.put(keel::String("~=", mr), neOp);
    cls.methods.put(keel::String("eq", mr), eqOp);
    cls.methods.put(keel::String("ne", mr), neOp);

    ctx.registerClass(keel::move(cls));
}

void h5ml_get_constant_names(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 0u, 0u, "H5ML.get_constant_names");
    auto *mr = ctx.engine->allocator();
    const auto tbl = allH5Constants();
    Value cell = numkit::cells::create(1u, tbl.size(), mr);
    for (keel::usize i = 0; i < tbl.size(); ++i) {
        numkit::cells::atMut(cell, i) = Value::fromString(tbl[i].name, mr);
    }
    outs[0] = keel::move(cell);
}

void h5ml_get_constant_value(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5ML.get_constant_value");
    const keel::i64 v = resolveConstOrInt(args[0], "H5ML.get_constant_value");
    outs[0] = Value::scalar(keel::as<keel::f64>(v), ctx.engine->allocator());
}

void h5ml_compare_values(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5ML.compare_values");
    const keel::i64 a = resolveConstOrInt(args[0], "H5ML.compare_values");
    const keel::i64 b = resolveConstOrInt(args[1], "H5ML.compare_values");
    outs[0] = Value::logicalScalar(a == b, ctx.engine->allocator());
}

keel::usize computeValueDiskBytes(const Value &v, keel::Allocator *mr, keel::StringRef fnName)
{
    if (const H5IdPayload *p = tryGetH5Id(v)) {
        if (p->isValid() && p->kind == H5IdKind::Datatype) {
            return p->datatype.is_vlen_string() ? 8u : p->datatype.byte_size;
        }
    }
    if (v.isStruct()) {
        if (v.numel() == 0u) return 0u;
        const auto fields = numkit::structs::fieldNamesInOrder(v, mr);
        keel::usize perElem = 0u;
        for (keel::usize i = 0; i < fields.size(); ++i) {
            perElem += computeValueDiskBytes(numkit::structs::field(v, fields[i].as_ref()), mr, fnName);
        }
        return perElem * v.numel();
    }
    if (v.type() == ValueType::CHAR) return v.numel();
    if (v.isLogical()) return v.numel();
    if (v.isNumeric()) return v.rawBytes();
    if (v.type() == ValueType::STRING) return v.numel() * 8u;
    throwH5Error(fnName, "unsupported variable type for sizeof/hoffset", "badSizeofType");
}

void h5ml_sizeof(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5ML.sizeof");
    auto *mr = ctx.engine->allocator();
    const keel::usize sz = computeValueDiskBytes(args[0], mr, "H5ML.sizeof");
    outs[0] = Value::scalar(keel::as<keel::f64>(sz), mr);
}

void h5ml_hoffset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5ML.hoffset");
    auto *mr = ctx.engine->allocator();
    if (!args[0].isStruct()) {
        throwH5Error("H5ML.hoffset", "first argument must be a struct", "badStruct");
    }
    const keel::String fieldName = requireScalarText(args[1], "H5ML.hoffset", "fieldname");
    const auto fields = numkit::structs::fieldNamesInOrder(args[0], mr);
    keel::usize offset = 0u;
    for (keel::usize i = 0; i < fields.size(); ++i) {
        if (fields[i].as_ref() == fieldName.as_ref()) {
            outs[0] = Value::scalar(keel::as<keel::f64>(offset), mr);
            return;
        }
        offset += computeValueDiskBytes(numkit::structs::field(args[0], fields[i].as_ref()), mr, "H5ML.hoffset");
    }
    throwH5Error("H5ML.hoffset", keel::format("field '{}' not found in struct", fieldName.as_ref()), "missingField");
}

void h5ml_get_mem_datatype(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5ML.get_mem_datatype");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &loc = requireValidH5Id(args[0], "H5ML.get_mem_datatype");
    keel::hdf5::Datatype dt(mr);
    if (loc.kind == H5IdKind::Dataset) {
        auto r = loc.dataset.datatype(mr);
        if (!r.is_ok()) throwFromKeelError("H5ML.get_mem_datatype", r.error());
        dt = toNativeDatatype(*r, mr);
    } else if (loc.kind == H5IdKind::Attr) {
        dt = toNativeDatatype(loc.attribute.datatype(), mr);
    } else if (loc.kind == H5IdKind::Datatype) {
        dt = toNativeDatatype(loc.datatype, mr);
    } else {
        throwH5Error("H5ML.get_mem_datatype", "expected a dataset, attribute, or datatype identifier");
    }
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::move(dt);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5ml_get_function_names(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 0u, 0u, "H5ML.get_function_names");
    auto *mr = ctx.engine->allocator();
    static constexpr keel::StringRef kFns[] = {
        "H5open", "H5close", "H5garbage_collect", "H5get_libversion", "H5set_free_list_limits",
        "H5Acreate", "H5Aopen", "H5Aclose", "H5Aread", "H5Awrite", "H5Adelete", "H5Aexists", "H5Aiterate",
        "H5Dcreate", "H5Dopen", "H5Dclose", "H5Dread", "H5Dwrite", "H5Dset_extent", "H5Dget_space", "H5Dget_type",
        "H5Fcreate", "H5Fopen", "H5Fclose", "H5Fflush", "H5Fis_hdf5", "H5Fget_filesize", "H5Fget_obj_count",
        "H5Gcreate", "H5Gopen", "H5Gclose", "H5Gget_info",
        "H5Iis_valid", "H5Iget_type", "H5Iget_name", "H5Iget_file_id", "H5Iget_ref", "H5Iinc_ref", "H5Idec_ref",
        "H5Lexists", "H5Lcreate_hard", "H5Lcreate_soft", "H5Lcreate_external", "H5Lcopy", "H5Lmove", "H5Ldelete",
        "H5Literate", "H5Lvisit",
        "H5Oopen", "H5Oclose", "H5Ocopy", "H5Oget_info", "H5Ovisit",
        "H5Pcreate", "H5Pcopy", "H5Pclose", "H5Pset_chunk", "H5Pset_deflate", "H5Pset_layout", "H5Pset_virtual",
        "H5Rcreate", "H5Rdereference", "H5Rget_region", "H5Rget_obj_type", "H5Rget_name",
        "H5Screate", "H5Screate_simple", "H5Scopy", "H5Sclose", "H5Sselect_hyperslab", "H5Sselect_elements",
        "H5Tcreate", "H5Tcopy", "H5Tclose", "H5Tcommit", "H5Topen", "H5Tinsert", "H5Tenum_create", "H5Tvlen_create",
        "H5Zfilter_avail", "H5Zget_filter_info",
    };
    constexpr keel::usize kCount = sizeof(kFns) / sizeof(kFns[0]);
    Value cell = numkit::cells::create(1u, kCount, mr);
    for (keel::usize i = 0; i < kCount; ++i) {
        numkit::cells::atMut(cell, i) = Value::fromString(kFns[i], mr);
    }
    outs[0] = keel::move(cell);
}

void h5ml_unwrap_ids(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    auto *mr = ctx.engine->allocator();
    const keel::usize count = (nargout == 0u && !args.empty()) ? 1u : ((nargout < outs.size()) ? nargout : outs.size());
    for (keel::usize i = 0; i < count && i < args.size(); ++i) {
        if (const H5IdPayload *p = tryGetH5Id(args[i])) {
            Value iv = Value::matrix(1u, 1u, ValueType::INT64, mr);
            iv.dataMut<keel::i64>()[0] = p->id;
            outs[i] = keel::move(iv);
        } else {
            outs[i] = args[i];
        }
    }
}

void h5ml_error_msg(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 0u, 0u, "H5ML.error_msg");
    outs[0] = Value::fromString("", ctx.engine->allocator());
}

void h5_noop(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext &) {}

void h5_get_libversion(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 0u, 0u, "H5.get_libversion");
    auto *mr = ctx.engine->allocator();
    outs[0] = Value::scalar(1.0, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(14.0, mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(4.0, mr);
}

void h5i_is_valid(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5I.is_valid");
    const H5IdPayload *p = tryGetH5Id(args[0]);
    outs[0] = Value::logicalScalar(p != nullptr && p->isValid(), ctx.engine->allocator());
}

void h5i_get_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5I.get_type");
    const H5IdPayload *p = tryGetH5Id(args[0]);
    keel::i64 t = -1;
    if (p && p->isValid()) {
        switch (p->kind) {
            case H5IdKind::File:      t = 1; break;
            case H5IdKind::Group:     t = 2; break;
            case H5IdKind::Datatype:  t = 3; break;
            case H5IdKind::Dataspace: t = 4; break;
            case H5IdKind::Dataset:   t = 5; break;
            case H5IdKind::Attr:      t = 6; break;
            case H5IdKind::PropList:  t = 10; break;
            case H5IdKind::Invalid:   t = -1; break;
        }
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(t), ctx.engine->allocator());
}

void h5i_get_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 1u, "H5I.get_name");
    checkH5Nargin(args.size(), 1u, 1u, "H5I.get_name");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.get_name");
    if (!p.objPath.empty()) {
        outs[0] = Value::fromString(p.objPath.as_ref(), mr);
        return;
    }
    if (p.fileBox && p.fileBox->file.is_open()) {
        keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
        if (p.kind == H5IdKind::Group) addr = p.group.addr();
        else if (p.kind == H5IdKind::Dataset) addr = p.dataset.addr();
        else if (p.kind == H5IdKind::Datatype && p.isCommittedType) addr = p.committedType.addr();
        else if (p.kind == H5IdKind::Attr) addr = p.attribute.owner_addr();
        if (addr != keel::hdf5::kUndefAddr) {
            auto nres = p.fileBox->file.get_object_name(addr, mr);
            if (nres.is_ok()) {
                outs[0] = Value::fromString(nres->as_ref(), mr);
                return;
            }
        }
    }
    outs[0] = Value::fromString("", mr);
}

void h5i_get_file_id(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5I.get_file_id");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.get_file_id");
    if (!p.fileBox || !p.fileBox->file.is_open()) {
        throwH5Error("H5I.get_file_id", "identifier is not associated with an open HDF5 file", "noFile");
    }
    auto fp = keel::make_arc_in<H5IdPayload>(mr, mr);
    fp->kind = H5IdKind::File;
    fp->fileBox = p.fileBox;
    fp->objPath = keel::String::from("/", mr);
    outs[0] = wrapH5Payload(keel::move(fp), mr);
}

void h5i_get_ref(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5I.get_ref");
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.get_ref");
    outs[0] = Value::scalar(keel::as<keel::f64>(p.userRefCount), ctx.engine->allocator());
}

void h5i_inc_ref(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5I.inc_ref");
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.inc_ref");
    ++p.userRefCount;
    outs[0] = Value::scalar(keel::as<keel::f64>(p.userRefCount), ctx.engine->allocator());
}

void h5i_dec_ref(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5I.dec_ref");
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.dec_ref");
    --p.userRefCount;
    const keel::i32 rem = p.userRefCount;
    if (rem <= 0) p.closeNow();
    outs[0] = Value::scalar(keel::as<keel::f64>(rem < 0 ? 0 : rem), ctx.engine->allocator());
}

void h5e_clear(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext &) {}

void h5e_walk(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5E.walk");
}

void h5e_get_major(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5E.get_major");
    const keel::i64 code = resolveConstOrInt(args[0], "H5E.get_major");
    outs[0] = Value::fromString((code == 0) ? "No error" : "HDF5 major error", ctx.engine->allocator());
}

void h5e_get_minor(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5E.get_minor");
    const keel::i64 code = resolveConstOrInt(args[0], "H5E.get_minor");
    outs[0] = Value::fromString((code == 0) ? "No error" : "HDF5 minor error", ctx.engine->allocator());
}

void h5z_filter_avail(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5Z.filter_avail");
    const keel::i64 fid = resolveConstOrInt(args[0], "H5Z.filter_avail");
    const bool avail = (fid >= 0 && fid <= 65535) &&
                       keel::hdf5::is_builtin_filter_available(keel::as<keel::u16>(fid));
    outs[0] = Value::logicalScalar(avail, ctx.engine->allocator());
}

void h5z_get_filter_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5Z.get_filter_info");
    const keel::i64 fid = resolveConstOrInt(args[0], "H5Z.get_filter_info");
    const bool avail = (fid >= 0 && fid <= 65535) &&
                       keel::hdf5::is_builtin_filter_available(keel::as<keel::u16>(fid));
    outs[0] = Value::scalar(avail ? 3.0 : 0.0, ctx.engine->allocator());
}

constexpr BuiltinEntry kH5CoreEntries[] = {
    {"H5ML.get_constant_names",  &h5ml_get_constant_names},
    {"H5ML.get_constant_value",  &h5ml_get_constant_value},
    {"H5ML.compare_values",      &h5ml_compare_values},
    {"H5ML.hoffset",             &h5ml_hoffset},
    {"H5ML.sizeof",              &h5ml_sizeof},
    {"H5ML.get_mem_datatype",    &h5ml_get_mem_datatype},
    {"H5ML.get_function_names",  &h5ml_get_function_names},
    {"H5ML.unwrap_ids",          &h5ml_unwrap_ids},
    {"H5ML.error_msg",           &h5ml_error_msg},
    {"H5.open",                  &h5_noop},
    {"H5.close",                 &h5_noop},
    {"H5.garbage_collect",       &h5_noop},
    {"H5.set_free_list_limits",  &h5_noop},
    {"H5.get_libversion",        &h5_get_libversion},
    {"H5I.is_valid",             &h5i_is_valid},
    {"H5I.get_type",             &h5i_get_type},
    {"H5I.get_name",             &h5i_get_name},
    {"H5I.get_file_id",          &h5i_get_file_id},
    {"H5I.get_ref",              &h5i_get_ref},
    {"H5I.inc_ref",              &h5i_inc_ref},
    {"H5I.dec_ref",              &h5i_dec_ref},
    {"H5E.clear",                &h5e_clear},
    {"H5E.walk",                 &h5e_walk},
    {"H5E.get_major",            &h5e_get_major},
    {"H5E.get_minor",            &h5e_get_minor},
    {"H5Z.filter_avail",         &h5z_filter_avail},
    {"H5Z.get_filter_info",      &h5z_get_filter_info},
};

} // namespace

void registerHdf5LowLevel(PluginContext &ctx)
{
    registerH5MlIdClass(ctx);
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5CoreEntries, sizeof(kH5CoreEntries) / sizeof(kH5CoreEntries[0])));
    registerHdf5LowH5f(ctx);
    registerHdf5LowH5g(ctx);
    registerHdf5LowPlist(ctx);
    registerHdf5LowPlistDcpl(ctx);
    registerHdf5LowPlistExt(ctx);
    registerHdf5LowH5s(ctx);
    registerHdf5LowH5t(ctx);
    registerHdf5LowH5tCompound(ctx);
    registerHdf5LowH5d(ctx);
    registerHdf5LowH5a(ctx);
    registerHdf5LowH5l(ctx);
    registerHdf5LowH5o(ctx);
    registerHdf5LowRefsDs(ctx);
}

} // namespace numkit::hdf5::low
