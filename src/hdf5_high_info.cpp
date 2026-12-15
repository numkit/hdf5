// src/hdf5_high_info.cpp
//
// High-level HDF5 inspection API (`h5info`, `h5disp`) backed by `keel::hdf5`.

#include "hdf5_vfs.hpp"

#include <keel/arena.h>
#include <keel/hash_map.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/text_format.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::hdf5 {

namespace {

using namespace numkit::hdf5::detail;

Value buildDatatypeInfoStruct(const keel::hdf5::Datatype &dt, keel::StringRef committedPath,
                              const keel::hdf5::CommittedDatatype *optCdt, keel::Allocator *mr);

Value buildDataspaceInfoStruct(const keel::hdf5::Dataspace &ds, keel::Allocator *mr)
{
    using keel::hdf5::SpaceClass;
    Value st = structs::create(mr);
    if (ds.space_class() == SpaceClass::Scalar) {
        structs::setField(st, 0, "Size", Value::Empty);
        structs::setField(st, 0, "MaxSize", Value::Empty);
        structs::setField(st, 0, "Type", Value::fromString("scalar", mr));
    } else if (ds.space_class() == SpaceClass::Null) {
        structs::setField(st, 0, "Size", Value::Empty);
        structs::setField(st, 0, "MaxSize", Value::Empty);
        structs::setField(st, 0, "Type", Value::fromString("null", mr));
    } else {
        structs::setField(st, 0, "Size", cDimsToInfoRowVector(ds.dims(), mr));
        structs::setField(st, 0, "MaxSize", cDimsToInfoRowVector(ds.max_dims(), mr));
        structs::setField(st, 0, "Type", Value::fromString("simple", mr));
    }
    return st;
}

template <class OwnerHandle>
Value buildAttributesStructArray(const OwnerHandle &owner, keel::Allocator *mr)
{
    auto namesRes = owner.list_attributes(keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr);
    if (!namesRes.is_ok() || namesRes->empty()) {
        return Value::Empty;
    }
    const auto &names = namesRes.value();
    Value arr = structs::createArray(names.size(), 1u, mr);
    for (keel::usize i = 0; i < names.size(); ++i) {
        auto aRes = owner.open_attribute(names[i].as_ref(), mr);
        if (!aRes.is_ok()) continue;
        const auto &attr = aRes.value();
        structs::setField(arr, i, "Name", Value::fromString(names[i].as_ref(), mr));
        structs::setField(arr, i, "Datatype", buildDatatypeInfoStruct(attr.datatype(), "", nullptr, mr));
        structs::setField(arr, i, "Dataspace", buildDataspaceInfoStruct(attr.dataspace(), mr));

        const auto mDims = cDimsToColMajorDims(attr.dataspace().dims(), mr);
        Value val = decodeMemoryElementsToValue(attr.datatype(), {}, mDims.as_ref(), nullptr, nullptr, &attr,
                                                /*scalarFixedStrAsChar=*/true, mr, "h5info");
        structs::setField(arr, i, "Value", keel::move(val));
    }
    return arr;
}

Value buildDatatypeInfoStruct(const keel::hdf5::Datatype &dt, keel::StringRef committedPath,
                              const keel::hdf5::CommittedDatatype *optCdt, keel::Allocator *mr)
{
    using namespace keel::hdf5;
    Value st = structs::create(mr);
    structs::setField(st, 0, "Name", Value::fromString(committedPath, mr));
    structs::setField(st, 0, "Class", Value::fromString(hdf5TypeClassString(dt), mr));

    keel::u32 reportedSize = dt.byte_size;
    Value typeField;

    if (dt.is_fixed_string() || dt.is_vlen_string()) {
        Value strSt = structs::create(mr);
        if (dt.is_vlen_string()) {
            structs::setField(strSt, 0, "Length", Value::fromString("H5T_VARIABLE", mr));
            reportedSize = 8u;
        } else {
            structs::setField(strSt, 0, "Length", Value::scalar(keel::as<keel::f64>(dt.byte_size), mr));
        }
        keel::StringRef padStr = "H5T_STR_NULLTERM";
        if (dt.str.pad == StringPad::NullPad) padStr = "H5T_STR_NULLPAD";
        else if (dt.str.pad == StringPad::SpacePad) padStr = "H5T_STR_SPACEPAD";
        structs::setField(strSt, 0, "Padding", Value::fromString(padStr, mr));
        structs::setField(strSt, 0, "CharacterSet",
                       Value::fromString((dt.str.encoding == CharEncoding::Utf8) ? "H5T_CSET_UTF8" : "H5T_CSET_ASCII", mr));
        structs::setField(strSt, 0, "CharacterType", Value::fromString("H5T_C_S1", mr));
        typeField = keel::move(strSt);
    } else if (dt.kind == TypeClass::Compound) {
        Value cmpSt = structs::create(mr);
        if (dt.members.empty()) {
            structs::setField(cmpSt, 0, "Member", Value::Empty);
        } else {
            Value memArr = structs::createArray(dt.members.size(), 1u, mr);
            for (keel::usize m = 0; m < dt.members.size(); ++m) {
                structs::setField(memArr, m, "Name", Value::fromString(dt.members[m].name.as_ref(), mr));
                structs::setField(memArr, m, "Datatype",
                                dt.members[m].type ? buildDatatypeInfoStruct(*dt.members[m].type, "", nullptr, mr)
                                                   : Value::Empty);
            }
            structs::setField(cmpSt, 0, "Member", keel::move(memArr));
        }
        typeField = keel::move(cmpSt);
    } else if (dt.kind == TypeClass::Enum) {
        Value enSt = structs::create(mr);
        structs::setField(enSt, 0, "Type",
                      dt.base_type ? Value::fromString(hdf5StandardTypeName(*dt.base_type, mr).as_ref(), mr)
                                   : Value::fromString("", mr));
        if (dt.enum_members.empty()) {
            structs::setField(enSt, 0, "Member", Value::Empty);
        } else {
            Value memArr = structs::createArray(dt.enum_members.size(), 1u, mr);
            for (keel::usize m = 0; m < dt.enum_members.size(); ++m) {
                structs::setField(memArr, m, "Name", Value::fromString(dt.enum_members[m].name.as_ref(), mr));
                keel::f64 numVal = 0.0;
                if (dt.base_type && dt.enum_members[m].raw_value.size() == dt.base_type->byte_size) {
                    keel::discard(convert_elements(*dt.base_type, dt.enum_members[m].raw_value.as_ref(), Datatype::float64(),
                                           keel::MutByteRef(reinterpret_cast<keel::u8 *>(&numVal), 8u), 1u));
                }
                structs::setField(memArr, m, "Value", Value::scalar(numVal, mr));
            }
            structs::setField(enSt, 0, "Member", keel::move(memArr));
        }
        typeField = keel::move(enSt);
    } else if (dt.kind == TypeClass::VarLen && dt.base_type) {
        typeField = buildDatatypeInfoStruct(*dt.base_type, "", nullptr, mr);
        reportedSize = 16u;
    } else if (dt.kind == TypeClass::Array && dt.base_type) {
        Value arSt = structs::create(mr);
        structs::setField(arSt, 0, "Dims", cDimsToInfoRowVector(dt.array_dims.as_ref(), mr));
        structs::setField(arSt, 0, "Datatype", buildDatatypeInfoStruct(*dt.base_type, "", nullptr, mr));
        typeField = keel::move(arSt);
    } else if (dt.kind == TypeClass::Opaque) {
        Value opSt = structs::create(mr);
        structs::setField(opSt, 0, "Length", Value::scalar(keel::as<keel::f64>(dt.byte_size), mr));
        structs::setField(opSt, 0, "Tag", Value::fromString(dt.opaque_tag.as_ref(), mr));
        typeField = keel::move(opSt);
    } else {
        typeField = Value::fromString(hdf5StandardTypeName(dt, mr).as_ref(), mr);
    }

    structs::setField(st, 0, "Type", keel::move(typeField));
    structs::setField(st, 0, "Size", Value::scalar(keel::as<keel::f64>(reportedSize), mr));
    structs::setField(st, 0, "Attributes", optCdt ? buildAttributesStructArray(*optCdt, mr) : Value::Empty);
    return st;
}

Value buildDatasetInfoStruct(const keel::hdf5::Dataset &ds, keel::StringRef leafName, bool includeFilename,
                             keel::StringRef filenameStr, keel::Allocator *mr)
{
    auto dtRes = ds.datatype(mr);
    auto spRes = ds.dataspace(mr);
    auto infRes = ds.info(mr);
    if (!dtRes.is_ok()) throwFromKeelError("h5info", dtRes.error(), leafName);
    if (!spRes.is_ok()) throwFromKeelError("h5info", spRes.error(), leafName);
    if (!infRes.is_ok()) throwFromKeelError("h5info", infRes.error(), leafName);

    const auto &dt = dtRes.value();
    const auto &sp = spRes.value();
    const auto &di = infRes.value();

    Value st = structs::create(mr);
    if (includeFilename) {
        structs::setField(st, 0, "Filename", Value::fromString(filenameStr, mr));
    }
    structs::setField(st, 0, "Name", Value::fromString(leafName, mr));
    structs::setField(st, 0, "Datatype", buildDatatypeInfoStruct(dt, "", nullptr, mr));
    structs::setField(st, 0, "Dataspace", buildDataspaceInfoStruct(sp, mr));

    if (di.layout == keel::hdf5::LayoutClass::Chunked && !di.chunk_dims.empty()) {
        structs::setField(st, 0, "ChunkSize", cDimsToInfoRowVector(di.chunk_dims.as_ref(), mr));
    } else {
        structs::setField(st, 0, "ChunkSize", Value::Empty);
    }

    if (di.has_fill_value && dt.is_vlen_string() && di.has_string_fill_value) {
        structs::setField(st, 0, "FillValue", strings::scalar(di.string_fill_value.as_ref(), mr));
    } else if (di.has_fill_value && !di.fill_value.empty()) {
        const keel::usize oneDims[2] = {1u, 1u};
        structs::setField(st, 0, "FillValue",
                    decodeMemoryElementsToValue(dt, di.fill_value.as_ref(),
                                                keel::ArrayRef<const keel::usize>(oneDims, 2u), nullptr, nullptr,
                                                nullptr, /*scalarFixedStrAsChar=*/true, mr, "h5info"));
    } else {
        structs::setField(st, 0, "FillValue", Value::Empty);
    }

    if (di.filters.empty()) {
        structs::setField(st, 0, "Filters", Value::Empty);
    } else {
        Value fArr = structs::createArray(di.filters.size(), 1u, mr);
        for (keel::usize i = 0; i < di.filters.size(); ++i) {
            const auto &fs = di.filters.filters[i];
            structs::setField(fArr, i, "Name", Value::fromString(fs.name.as_ref(), mr));
            if (fs.cd_values.empty()) {
                structs::setField(fArr, i, "Data", Value::Empty);
            } else {
                Value cdCol = Value::matrix(fs.cd_values.size(), 1u, ValueType::DOUBLE, mr);
                keel::f64 *dst = cdCol.dataMut<keel::f64>();
                for (keel::usize k = 0; k < fs.cd_values.size(); ++k) {
                    dst[k] = keel::as<keel::f64>(fs.cd_values[k]);
                }
                structs::setField(fArr, i, "Data", keel::move(cdCol));
            }
        }
        structs::setField(st, 0, "Filters", keel::move(fArr));
    }

    structs::setField(st, 0, "Attributes", buildAttributesStructArray(ds, mr));
    return st;
}

Value buildGroupInfoRecursive(const keel::hdf5::Group &grp, keel::StringRef fullGroupPath, bool includeFilename,
                              keel::StringRef filenameStr, keel::HashMap<keel::hdf5::Addr, keel::String> &visitedAddrs,
                              keel::Allocator *mr)
{
    using namespace keel::hdf5;
    visitedAddrs.put(grp.addr(), keel::String::from(fullGroupPath, mr));

    auto linksRes = grp.list_links(IndexField::Name, IterOrder::Increasing, mr);
    if (!linksRes.is_ok()) throwFromKeelError("h5info", linksRes.error(), fullGroupPath);
    const auto &links = linksRes.value();

    keel::Array<Value> childGroups(mr);
    keel::Array<Value> childDatasets(mr);
    keel::Array<Value> childDatatypes(mr);
    keel::Array<Value> childLinks(mr);

    struct PendingGroup {
        Group handle;
        keel::String path;
    };
    keel::Array<PendingGroup> subGroups(mr);

    for (keel::usize i = 0; i < links.size(); ++i) {
        const LinkInfo &li = links[i];
        if (li.type == LinkType::Soft) {
            Value lst = structs::create(mr);
            structs::setField(lst, 0, "Name", Value::fromString(li.name.as_ref(), mr));
            structs::setField(lst, 0, "Type", Value::fromString("soft link", mr));
            Value c = cells::create(1u, 1u, mr);
            cells::atMut(c, 0) = Value::fromString(li.soft_target.as_ref(), mr);
            structs::setField(lst, 0, "Value", keel::move(c));
            childLinks.push_back(keel::move(lst));
            continue;
        }
        if (li.type == LinkType::External) {
            Value lst = structs::create(mr);
            structs::setField(lst, 0, "Name", Value::fromString(li.name.as_ref(), mr));
            structs::setField(lst, 0, "Type", Value::fromString("external link", mr));
            Value c = cells::create(1u, 2u, mr);
            cells::atMut(c, 0) = Value::fromString(li.ext_file.as_ref(), mr);
            cells::atMut(c, 1) = Value::fromString(li.ext_object_path.as_ref(), mr);
            structs::setField(lst, 0, "Value", keel::move(c));
            childLinks.push_back(keel::move(lst));
            continue;
        }

        keel::String childPath(mr);
        if (fullGroupPath == "/") {
            childPath.push_back('/');
            childPath.append(li.name.as_ref());
        } else {
            childPath.append(fullGroupPath);
            childPath.push_back('/');
            childPath.append(li.name.as_ref());
        }

        if (const keel::String *firstPath = visitedAddrs.get(li.target_addr)) {
            Value lst = structs::create(mr);
            structs::setField(lst, 0, "Name", Value::fromString(li.name.as_ref(), mr));
            structs::setField(lst, 0, "Type", Value::fromString("hard link", mr));
            Value c = cells::create(1u, 1u, mr);
            cells::atMut(c, 0) = Value::fromString(firstPath->as_ref(), mr);
            structs::setField(lst, 0, "Value", keel::move(c));
            childLinks.push_back(keel::move(lst));
            continue;
        }

        auto oiRes = grp.child_object_info(li.name.as_ref());
        if (!oiRes.is_ok()) continue;

        if (oiRes->type == ObjectType::Dataset) {
            visitedAddrs.put(li.target_addr, childPath.clone(mr));
            auto dsRes = grp.open_dataset(li.name.as_ref());
            if (dsRes.is_ok()) {
                childDatasets.push_back(buildDatasetInfoStruct(*dsRes, li.name.as_ref(), false, filenameStr, mr));
            }
        } else if (oiRes->type == ObjectType::CommittedDatatype) {
            visitedAddrs.put(li.target_addr, childPath.clone(mr));
            auto dtObjRes = grp.open_datatype(li.name.as_ref());
            if (dtObjRes.is_ok()) {
                auto dtValRes = dtObjRes->datatype(mr);
                if (dtValRes.is_ok()) {
                    childDatatypes.push_back(
                        buildDatatypeInfoStruct(*dtValRes, childPath.as_ref(), &dtObjRes.value(), mr));
                }
            }
        } else if (oiRes->type == ObjectType::Group) {
            visitedAddrs.put(li.target_addr, childPath.clone(mr));
            auto subRes = grp.open_group(li.name.as_ref());
            if (subRes.is_ok()) {
                subGroups.push_back(PendingGroup{keel::move(subRes.value()), keel::move(childPath)});
            }
        }
    }

    for (keel::usize g = 0; g < subGroups.size(); ++g) {
        childGroups.push_back(buildGroupInfoRecursive(subGroups[g].handle, subGroups[g].path.as_ref(), false,
                                                      filenameStr, visitedAddrs, mr));
    }

    auto packStructColumn = [&](keel::Array<Value> &items) -> Value {
        if (items.empty()) return Value::Empty;
        Value sa = structs::createArray(items.size(), 1u, mr);
        const auto fields = structs::fieldNamesInOrder(items[0], mr);
        for (keel::usize r = 0; r < items.size(); ++r) {
            for (keel::usize f = 0; f < fields.size(); ++f) {
                structs::setField(sa, r, fields[f].as_ref(), structs::field(items[r], fields[f].as_ref()));
            }
        }
        return sa;
    };

    Value st = structs::create(mr);
    if (includeFilename) {
        structs::setField(st, 0, "Filename", Value::fromString(filenameStr, mr));
    }
    structs::setField(st, 0, "Name", Value::fromString(fullGroupPath, mr));
    structs::setField(st, 0, "Groups", packStructColumn(childGroups));
    structs::setField(st, 0, "Datasets", packStructColumn(childDatasets));
    structs::setField(st, 0, "Datatypes", packStructColumn(childDatatypes));
    structs::setField(st, 0, "Links", packStructColumn(childLinks));
    structs::setField(st, 0, "Attributes", buildAttributesStructArray(grp, mr));
    return st;
}

void appendIndent(keel::String &out, keel::usize depth)
{
    for (keel::usize i = 0; i < depth * 4u; ++i) out.push_back(' ');
}

void appendSizeVec(keel::String &out, const Value &szVal)
{
    if (szVal.isEmpty()) {
        out.append("1x1");
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto szD = coerce::viewDouble(szVal, scratch);
    for (keel::usize i = 0; i < szVal.numel(); ++i) {
        if (i > 0u) out.push_back('x');
        const keel::f64 d = szD[i];
        if (!keel::is_finite(d)) {
            out.append("Inf");
        } else {
            out.append(keel::format("{}", keel::as<keel::u64>(d)));
        }
    }
}

keel::StringRef refClassHintForHdf5(keel::StringRef h5StdName) noexcept
{
    if (h5StdName == "H5T_IEEE_F64LE" || h5StdName == "H5T_IEEE_F64BE") return "double";
    if (h5StdName == "H5T_IEEE_F32LE" || h5StdName == "H5T_IEEE_F32BE") return "single";
    if (h5StdName == "H5T_IEEE_F16LE" || h5StdName == "H5T_IEEE_F16BE") return "half";
    if (h5StdName == "H5T_STD_I8LE"   || h5StdName == "H5T_STD_I8BE")   return "int8";
    if (h5StdName == "H5T_STD_U8LE"   || h5StdName == "H5T_STD_U8BE")   return "uint8";
    if (h5StdName == "H5T_STD_I16LE"  || h5StdName == "H5T_STD_I16BE")  return "int16";
    if (h5StdName == "H5T_STD_U16LE"  || h5StdName == "H5T_STD_U16BE")  return "uint16";
    if (h5StdName == "H5T_STD_I32LE"  || h5StdName == "H5T_STD_I32BE")  return "int32";
    if (h5StdName == "H5T_STD_U32LE"  || h5StdName == "H5T_STD_U32BE")  return "uint32";
    if (h5StdName == "H5T_STD_I64LE"  || h5StdName == "H5T_STD_I64BE")  return "int64";
    if (h5StdName == "H5T_STD_U64LE"  || h5StdName == "H5T_STD_U64BE")  return "uint64";
    return {};
}

void formatAttributesDisp(keel::String &out, const Value &attrs, keel::usize depth)
{
    if (attrs.isEmpty() || !attrs.isStruct()) return;
    appendIndent(out, depth);
    out.append("Attributes:\n");
    for (keel::usize i = 0; i < attrs.numel(); ++i) {
        const auto &elem = structs::arrayElem(attrs, i);
        const Value *nm = elem.get(keel::String("Name"));
        const Value *vl = elem.get(keel::String("Value"));
        appendIndent(out, depth + 1u);
        out.append(keel::format("'{}':  ", nm ? nm->asStringRef() : keel::StringRef{}));
        if (vl) {
            if (vl->type() == ValueType::CHAR) {
                out.append(keel::format("'{}'", vl->asStringRef()));
            } else if (vl->type() == ValueType::STRING && vl->numel() == 1u) {
                out.append(keel::format("\"{}\"", strings::elemRef(*vl, 0)));
            } else if (vl->isNumeric() && vl->numel() == 1u) {
                char nbuf[64];
                out.append(keel::format_f64_general_to(vl->toComplexScalar().real(), 6, nbuf));
            } else {
                out.append(debugString(*vl).as_ref());
            }
        }
        out.push_back('\n');
    }
}

void formatDatasetDisp(keel::String &out, const Value &dsInfo, bool minMode, keel::usize depth)
{
    const keel::StringRef nm = structs::field(dsInfo, "Name").asStringRef();
    appendIndent(out, depth);
    out.append(keel::format("Dataset '{}' \n", nm));
    if (minMode) return;

    const Value &sp = structs::field(dsInfo, "Dataspace");
    const keel::StringRef spType = structs::field(sp, "Type").asStringRef();
    appendIndent(out, depth + 1u);
    out.append("Size:  ");
    if (spType == "scalar") {
        out.append("scalar\n");
    } else if (spType == "null") {
        out.append("null\n");
    } else {
        appendSizeVec(out, structs::field(sp, "Size"));
        out.push_back('\n');
        appendIndent(out, depth + 1u);
        out.append("MaxSize:  ");
        appendSizeVec(out, structs::field(sp, "MaxSize"));
        out.push_back('\n');
    }

    const Value &dt = structs::field(dsInfo, "Datatype");
    const keel::StringRef dtCls = structs::field(dt, "Class").asStringRef();
    appendIndent(out, depth + 1u);
    out.append("Datatype:   ");
    if (structs::field(dt, "Type").type() == ValueType::CHAR) {
        const keel::StringRef tstr = structs::field(dt, "Type").asStringRef();
        out.append(tstr);
        const keel::StringRef hint = refClassHintForHdf5(tstr);
        if (!hint.empty()) {
            out.append(keel::format(" ({})", hint));
        }
    } else {
        out.append(dtCls);
    }
    out.push_back('\n');

    const Value &cs = structs::field(dsInfo, "ChunkSize");
    if (!cs.isEmpty()) {
        appendIndent(out, depth + 1u);
        out.append("ChunkSize:  ");
        appendSizeVec(out, cs);
        out.push_back('\n');
    }

    const Value &filts = structs::field(dsInfo, "Filters");
    if (!filts.isEmpty() && filts.isStruct()) {
        appendIndent(out, depth + 1u);
        out.append("Filters:  ");
        for (keel::usize i = 0; i < filts.numel(); ++i) {
            if (i > 0u) out.append(", ");
            const auto &fe = structs::arrayElem(filts, i);
            const Value *fnm = fe.get(keel::String("Name"));
            const Value *fdt = fe.get(keel::String("Data"));
            const keel::StringRef fname = fnm ? fnm->asStringRef() : keel::StringRef{};
            out.append(fname);
            if (fname == "deflate" && fdt && !fdt->isEmpty()) {
                keel::ArenaTemp scratch = keel::get_scratch();
                out.append(keel::format("({})", keel::as<keel::u32>(coerce::viewDouble(*fdt, scratch)[0])));
            }
        }
        out.push_back('\n');
    }

    const Value &fv = structs::field(dsInfo, "FillValue");
    if (!fv.isEmpty()) {
        if (fv.isNumeric() && fv.numel() == 1u) {
            appendIndent(out, depth + 1u);
            char nbuf[64];
            out.append(keel::format("FillValue:  {}\n", keel::format_f64_general_to(fv.toComplexScalar().real(), 6, nbuf)));
        } else if (fv.type() == ValueType::STRING && fv.numel() == 1u) {
            appendIndent(out, depth + 1u);
            out.append(keel::format("FillValue:  \"{}\"\n", strings::elemRef(fv, 0)));
        } else if (fv.type() == ValueType::CHAR) {
            appendIndent(out, depth + 1u);
            out.append(keel::format("FillValue:  '{}'\n", fv.asStringRef()));
        }
    }

    formatAttributesDisp(out, structs::field(dsInfo, "Attributes"), depth + 1u);
}

void formatGroupDisp(keel::String &out, const Value &grpInfo, bool minMode, keel::usize depth)
{
    appendIndent(out, depth);
    out.append(keel::format("Group '{}' \n", structs::field(grpInfo, "Name").asStringRef()));
    if (!minMode) {
        formatAttributesDisp(out, structs::field(grpInfo, "Attributes"), depth + 1u);
    }

    const Value &links = structs::field(grpInfo, "Links");
    if (!links.isEmpty() && links.isStruct()) {
        for (keel::usize i = 0; i < links.numel(); ++i) {
            const auto &le = structs::arrayElem(links, i);
            const Value *lnm = le.get(keel::String("Name"));
            appendIndent(out, depth + 1u);
            out.append(keel::format("Link '{}'\n", lnm ? lnm->asStringRef() : keel::StringRef{}));
            if (!minMode) {
                const Value *ltp = le.get(keel::String("Type"));
                const Value *lvl = le.get(keel::String("Value"));
                appendIndent(out, depth + 2u);
                out.append(keel::format("Type:   {}\n", ltp ? ltp->asStringRef() : keel::StringRef{}));
                if (lvl && lvl->isCell() && lvl->numel() >= 1u) {
                    appendIndent(out, depth + 2u);
                    out.append(keel::format("Target: '{}'\n", cells::at(*lvl, 0).asStringRef()));
                }
            }
        }
    }

    const Value &dtypes = structs::field(grpInfo, "Datatypes");
    if (!dtypes.isEmpty() && dtypes.isStruct()) {
        for (keel::usize i = 0; i < dtypes.numel(); ++i) {
            const auto &de = structs::arrayElem(dtypes, i);
            const Value *dnm = de.get(keel::String("Name"));
            appendIndent(out, depth + 1u);
            out.append(keel::format("Datatype '{}'\n", dnm ? dnm->asStringRef() : keel::StringRef{}));
        }
    }

    const Value &dsets = structs::field(grpInfo, "Datasets");
    if (!dsets.isEmpty() && dsets.isStruct()) {
        for (keel::usize i = 0; i < dsets.numel(); ++i) {
            Value sub = structs::create();
            const auto &de = structs::arrayElem(dsets, i);
            for (const auto &kv : de) {
                structs::setField(sub, 0, kv.key.as_ref(), kv.value);
            }
            formatDatasetDisp(out, sub, minMode, depth + 1u);
        }
    }

    const Value &grps = structs::field(grpInfo, "Groups");
    if (!grps.isEmpty() && grps.isStruct()) {
        for (keel::usize i = 0; i < grps.numel(); ++i) {
            Value sub = structs::create();
            const auto &ge = structs::arrayElem(grps, i);
            for (const auto &kv : ge) {
                structs::setField(sub, 0, kv.key.as_ref(), kv.value);
            }
            formatGroupDisp(out, sub, minMode, depth + 1u);
        }
    }
}

} // namespace

Value h5info(const Value &filename, const Value &location, keel::ArrayRef<Value> opts,
             FsContext *fs, keel::Allocator *mr)
{
    mr = effectiveAlloc(mr);
    const keel::String userFilename = requireScalarText(filename, "h5info", "filename");

    keel::String loc = keel::String::from("/", mr);
    if (!location.isEmpty() || !opts.empty()) {
        if (opts.empty()) {
            loc = requireScalarText(location, "h5info", "location");
        } else if (opts.size() == 1u) {
            const keel::String optKey = requireScalarText(location, "h5info", "option");
            if (!optKey.equals_ignore_ascii_case("TextEncoding")) {
                throwH5Error("h5info", keel::format("unknown parameter '{}'", optKey.as_ref()), "unknownOption");
            }
            keel::discard(requireScalarText(opts[0], "h5info", "TextEncoding"));
        } else if (opts.size() == 2u) {
            loc = requireScalarText(location, "h5info", "location");
            const keel::String optKey = requireScalarText(opts[0], "h5info", "option");
            if (!optKey.equals_ignore_ascii_case("TextEncoding")) {
                throwH5Error("h5info", keel::format("unknown parameter '{}'", optKey.as_ref()), "unknownOption");
            }
            keel::discard(requireScalarText(opts[1], "h5info", "TextEncoding"));
        } else {
            throwH5Error("h5info", "too many input arguments", "wrongNumArgs");
        }
    }
    if (loc.empty() || loc[0] != '/') {
        throwH5Error("h5info", "location must start with '/'", "badLocation");
    }

    keel::String resolvedFilename(mr);
    keel::hdf5::File f = openHdf5Read(fs, userFilename.as_ref(), "h5info", &resolvedFilename, {}, mr);
    keel::HashMap<keel::hdf5::Addr, keel::String> visited(mr);

    if (loc.as_ref() == "/") {
        return buildGroupInfoRecursive(f.root(), "/", true, resolvedFilename.as_ref(), visited, mr);
    }

    auto oiRes = f.root().child_object_info(loc.as_ref());
    if (!oiRes.is_ok()) throwFromKeelError("h5info", oiRes.error(), loc.as_ref());

    keel::StringRef trimmed = loc.as_ref();
    while (trimmed.size() > 1u && trimmed[trimmed.size() - 1u] == '/') {
        trimmed = trimmed.substr(0u, trimmed.size() - 1u);
    }
    keel::usize slashPos = trimmed.size();
    while (slashPos > 0u && trimmed[slashPos - 1u] != '/') --slashPos;
    const keel::StringRef leaf = trimmed.substr(slashPos);

    if (oiRes->type == keel::hdf5::ObjectType::Group) {
        auto gRes = f.open_group(trimmed);
        if (!gRes.is_ok()) throwFromKeelError("h5info", gRes.error(), trimmed);
        return buildGroupInfoRecursive(*gRes, trimmed, true, resolvedFilename.as_ref(), visited, mr);
    } else if (oiRes->type == keel::hdf5::ObjectType::Dataset) {
        auto dRes = f.open_dataset(trimmed);
        if (!dRes.is_ok()) throwFromKeelError("h5info", dRes.error(), trimmed);
        return buildDatasetInfoStruct(*dRes, leaf, true, resolvedFilename.as_ref(), mr);
    } else if (oiRes->type == keel::hdf5::ObjectType::CommittedDatatype) {
        auto dtRes = f.open_datatype(trimmed);
        if (!dtRes.is_ok()) throwFromKeelError("h5info", dtRes.error(), trimmed);
        auto innerDt = dtRes->datatype(mr);
        if (!innerDt.is_ok()) throwFromKeelError("h5info", innerDt.error(), trimmed);
        Value st = buildDatatypeInfoStruct(*innerDt, trimmed, &dtRes.value(), mr);
        structs::setField(st, 0, "Filename", Value::fromString(resolvedFilename.as_ref(), mr));
        return st;
    }
    throwH5Error("h5info", "unsupported HDF5 object type");
}

void h5disp(const Value &filename, keel::FunctionRef<void(keel::StringRef)> out,
            keel::ArrayRef<Value> opts, FsContext *fs, keel::Allocator *mr)
{
    mr = effectiveAlloc(mr);
    const keel::String userFilename = requireScalarText(filename, "h5disp", "filename");

    keel::String loc = keel::String::from("/", mr);
    bool minMode = false;

    keel::usize idx = 0u;
    if (idx < opts.size()) {
        keel::String s1 = requireScalarText(opts[idx], "h5disp", "argument");
        if (!s1.equals_ignore_ascii_case("TextEncoding")) {
            if (s1.is_one_of_ignore_ascii_case({"min", "simple"})) {
                minMode = s1.equals_ignore_ascii_case("min");
                ++idx;
            } else {
                loc = keel::move(s1);
                ++idx;
                if (idx < opts.size()) {
                    const keel::String s2 = requireScalarText(opts[idx], "h5disp", "mode");
                    if (!s2.equals_ignore_ascii_case("TextEncoding")) {
                        if (!s2.is_one_of_ignore_ascii_case({"min", "simple"})) {
                            throwH5Error("h5disp", "mode must be 'simple' or 'min'", "badMode");
                        }
                        minMode = s2.equals_ignore_ascii_case("min");
                        ++idx;
                    }
                }
            }
        }
    }
    argcheck::ArgParser parser(opts.slice(idx), "h5disp", 2u + idx);
    parser.forEachRawNvPair(
        [&](keel::StringRef opt, const Value &val) {
            if (!opt.equals_ignore_ascii_case("TextEncoding")) {
                throwH5Error("h5disp", keel::format("unknown parameter '{}'", opt), "unknownOption");
            }
            keel::discard(requireScalarText(val, "h5disp", "TextEncoding"));
        },
        "nk:imagesci:h5disp:badOption",
        "nk:imagesci:h5disp:badOption");

    const Value infoVal = h5info(filename, Value::fromString(loc.as_ref(), mr), {}, fs, mr);

    const keel::StringRef baseName = keel::path_basename(userFilename.as_ref());
    keel::String text(mr);
    text.append(keel::format("HDF5 {} \n", baseName.empty() ? userFilename.as_ref() : baseName));

    if (structs::hasField(infoVal, "Groups")) {
        formatGroupDisp(text, infoVal, minMode, 0u);
    } else if (structs::hasField(infoVal, "Dataspace")) {
        formatDatasetDisp(text, infoVal, minMode, 0u);
    } else {
        text.append(keel::format("Datatype '{}'\n", structs::field(infoVal, "Name").asStringRef()));
    }

    if (out) {
        out(text.as_ref());
    }
}

} // namespace numkit::hdf5
