// src/hdf5_low_h5a.cpp
//
// Low-level HDF5 `H5A` Attribute operations (16/16 + `exists`).

#include "hdf5_low_helpers.hpp"
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <keel/array.h>

namespace numkit::hdf5::low {

namespace {

Value buildAttrInfoStruct(const keel::hdf5::Attribute &attr, keel::Allocator *mr, keel::StringRef fnName)
{
    auto ai = attr.info(mr);
    if (!ai.is_ok()) throwFromKeelError(fnName, ai.error());
    Value st = numkit::structs::create(mr);
    numkit::structs::setField(st, 0, "corder_valid", Value::logicalScalar(ai->creation_order_valid, mr));
    numkit::structs::setField(st, 0, "corder", Value::scalar(keel::as<keel::f64>(ai->creation_order), mr));
    numkit::structs::setField(st, 0, "cset", Value::scalar((ai->name_encoding == keel::hdf5::CharEncoding::Utf8) ? 1.0 : 0.0, mr));
    numkit::structs::setField(st, 0, "data_size", Value::scalar(keel::as<keel::f64>(ai->data_size_bytes), mr));
    return st;
}

keel::Array<keel::String> listAttrsOnPayload(H5IdPayload &loc, keel::hdf5::IndexField idxField,
                                             keel::hdf5::IterOrder order, keel::Allocator *mr, keel::StringRef fnName)
{
    keel::Result<keel::Array<keel::String>> res = keel::Error{keel::ErrorCode::InvalidArgument, 0};
    if (loc.kind == H5IdKind::Dataset) res = loc.dataset.list_attributes(idxField, order, mr);
    else if (loc.kind == H5IdKind::Group) res = loc.group.list_attributes(idxField, order, mr);
    else if (loc.kind == H5IdKind::Datatype && loc.isCommittedType)
        res = loc.committedType.list_attributes(idxField, order, mr);
    else if (loc.kind == H5IdKind::File) res = loc.fileBox->file.root().list_attributes(idxField, order, mr);
    if (!res.is_ok()) throwFromKeelError(fnName, res.error());
    return keel::move(*res);
}

keel::Result<keel::hdf5::Attribute> openAttrOnPayload(H5IdPayload &loc, keel::StringRef attrName, keel::Allocator *mr)
{
    if (loc.kind == H5IdKind::Dataset) return loc.dataset.open_attribute(attrName, mr);
    if (loc.kind == H5IdKind::Group) return loc.group.open_attribute(attrName, mr);
    if (loc.kind == H5IdKind::Datatype && loc.isCommittedType) return loc.committedType.open_attribute(attrName, mr);
    if (loc.kind == H5IdKind::File) return loc.fileBox->file.root().open_attribute(attrName, mr);
    return keel::Error{keel::ErrorCode::InvalidArgument, 0};
}

void h5a_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 4u || args.size() > 6u) throwH5Error("H5A.create", "expected 4..6 arguments");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.create");
    const keel::String attrName = requireScalarText(args[1], "H5A.create", "attr_name");
    const auto dt = resolveDatatypeArg(args[2], mr, "H5A.create");
    const H5IdPayload &sp = requireValidH5Id(args[3], "H5A.create", H5IdKind::Dataspace);

    keel::hdf5::AttributeCreateProps acpl{};
    if (args.size() >= 5u) {
        if (const auto *ap = resolveOptionalPlist(args[4], PListKind::AttributeCreate, "H5A.create")) acpl = ap->acpl;
    }

    keel::Result<keel::hdf5::Attribute> aRes = keel::Error{keel::ErrorCode::InvalidArgument, 0};
    if (loc.kind == H5IdKind::Dataset) {
        aRes = loc.dataset.create_attribute(attrName.as_ref(), dt, sp.dataspace, acpl, mr);
    } else if (loc.kind == H5IdKind::Group) {
        aRes = loc.group.create_attribute(attrName.as_ref(), dt, sp.dataspace, acpl, mr);
    } else if (loc.kind == H5IdKind::Datatype && loc.isCommittedType) {
        aRes = loc.committedType.create_attribute(attrName.as_ref(), dt, sp.dataspace, acpl, mr);
    } else if (loc.kind == H5IdKind::File) {
        auto root = loc.fileBox->file.root();
        aRes = root.create_attribute(attrName.as_ref(), dt, sp.dataspace, acpl, mr);
    } else {
        throwH5Error("H5A.create", "invalid parent object for attribute");
    }
    if (!aRes.is_ok()) throwFromKeelError("H5A.create", aRes.error(), attrName.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = loc.fileBox;
    hp->objPath = loc.objPath.clone(mr);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 3u, "H5A.open");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.open");
    const keel::String attrName = requireScalarText(args[1], "H5A.open", "attr_name");

    auto aRes = openAttrOnPayload(loc, attrName.as_ref(), mr);
    if (!aRes.is_ok()) throwFromKeelError("H5A.open", aRes.error(), attrName.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = loc.fileBox;
    hp->objPath = loc.objPath.clone(mr);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_open_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5A.open_idx");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.open_idx");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    const auto names = listAttrsOnPayload(loc, keel::hdf5::IndexField::CreationOrder, keel::hdf5::IterOrder::Increasing,
                                          mr, "H5A.open_idx");
    if (idx >= names.size()) throwH5Error("H5A.open_idx", "attribute index out of range");

    auto aRes = openAttrOnPayload(loc, names[idx].as_ref(), mr);
    if (!aRes.is_ok()) throwFromKeelError("H5A.open_idx", aRes.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = loc.fileBox;
    hp->objPath = loc.objPath.clone(mr);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_open_by_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 5u, "H5A.open_by_name");
    auto *mr = ctx.engine->allocator();
    const keel::String objName = requireScalarText(args[1], "H5A.open_by_name", "obj_name");
    const keel::String attrName = requireScalarText(args[2], "H5A.open_by_name", "attr_name");
    auto tgt = resolveGroupAndRelPath(args[0], objName.as_ref(), "H5A.open_by_name", /*followLeafMount=*/true, mr);
    auto &fbox = tgt.fileBox;
    auto &baseGrp = tgt.baseGroup;

    auto oi = (tgt.relPath.empty() || tgt.relPath == ".") ? baseGrp.object_info()
                                                          : baseGrp.child_object_info(tgt.relPath.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5A.open_by_name", oi.error());
    keel::Result<keel::hdf5::Attribute> aRes = keel::Error{keel::ErrorCode::NotFound, 0};
    if (oi->type == keel::hdf5::ObjectType::Group) {
        auto g = fbox->file.deref_group(keel::hdf5::ObjectRef{oi->addr});
        if (g.is_ok()) aRes = g->open_attribute(attrName.as_ref(), mr);
    } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
        auto d = fbox->file.deref_dataset(keel::hdf5::ObjectRef{oi->addr});
        if (d.is_ok()) aRes = d->open_attribute(attrName.as_ref(), mr);
    } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
        auto t = fbox->file.deref_datatype(keel::hdf5::ObjectRef{oi->addr});
        if (t.is_ok()) aRes = t->open_attribute(attrName.as_ref(), mr);
    }
    if (!aRes.is_ok()) throwFromKeelError("H5A.open_by_name", aRes.error(), attrName.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = keel::move(fbox);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_open_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 5u, 7u, "H5A.open_by_idx");
    auto *mr = ctx.engine->allocator();
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5A.open_by_idx");
    const keel::String objName = requireScalarText(args[1], "H5A.open_by_idx", "obj_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5A.open_by_idx"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5A.open_by_idx"));
    const keel::usize idx = keel::as<keel::usize>(args[4].toScalar());

    auto oi = (objName.empty() || objName == ".") ? baseGrp.object_info() : baseGrp.child_object_info(objName.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5A.open_by_idx", oi.error());

    keel::Result<keel::hdf5::Attribute> aRes = keel::Error{keel::ErrorCode::NotFound, 0};
    if (oi->type == keel::hdf5::ObjectType::Group) {
        auto g = fbox->file.deref_group(keel::hdf5::ObjectRef{oi->addr});
        auto names = g->list_attributes(idxField, order, mr);
        if (!names.is_ok() || idx >= names->size()) throwH5Error("H5A.open_by_idx", "index out of range");
        aRes = g->open_attribute((*names)[idx].as_ref(), mr);
    } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
        auto d = fbox->file.deref_dataset(keel::hdf5::ObjectRef{oi->addr});
        auto names = d->list_attributes(idxField, order, mr);
        if (!names.is_ok() || idx >= names->size()) throwH5Error("H5A.open_by_idx", "index out of range");
        aRes = d->open_attribute((*names)[idx].as_ref(), mr);
    } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
        auto t = fbox->file.deref_datatype(keel::hdf5::ObjectRef{oi->addr});
        auto names = t->list_attributes(idxField, order, mr);
        if (!names.is_ok() || idx >= names->size()) throwH5Error("H5A.open_by_idx", "index out of range");
        aRes = t->open_attribute((*names)[idx].as_ref(), mr);
    }
    if (!aRes.is_ok()) throwFromKeelError("H5A.open_by_idx", aRes.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = keel::move(fbox);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_iterate(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 3u && args.size() != 5u && args.size() != 6u) {
        throwH5Error("H5A.iterate", "expected 3, 5, or 6 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.iterate");

    if (args.size() == 3u) {
        const keel::usize startIdx = args[1].isEmpty() ? 0u : keel::as<keel::usize>(args[1].toScalar());
        const Value &cbHandle = args[2];
        const auto names = listAttrsOnPayload(loc, keel::hdf5::IndexField::CreationOrder,
                                              keel::hdf5::IterOrder::Increasing, mr, "H5A.iterate");
        keel::f64 status = 0.0;
        keel::usize idxStop = startIdx;
        for (keel::usize i = startIdx; i < names.size(); ++i) {
            idxStop = i + 1u;
            Value cbArgs[2] = {args[0], Value::fromString(names[i].as_ref(), mr)};
            auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 2u), 1u, ctx.env);
            if (!cbOuts.empty()) status = cbOuts[0].toScalar();
            if (status < 0.0) throwH5Error("H5A.iterate", "callback returned negative status");
            if (status > 0.0) break;
        }
        outs[0] = Value::scalar(status, mr);
        if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxStop), mr);
        return;
    }

    const auto idxField = toIndexField(resolveConstOrInt(args[1], "H5A.iterate"));
    const auto order = toIterOrder(resolveConstOrInt(args[2], "H5A.iterate"));
    const keel::usize startIdx = args[3].isEmpty() ? 0u : keel::as<keel::usize>(args[3].toScalar());
    const Value &cbHandle = args[4];
    Value cdata = (args.size() >= 6u) ? args[5] : Value::Empty;

    const auto names = listAttrsOnPayload(loc, idxField, order, mr, "H5A.iterate");
    keel::f64 status = 0.0;
    keel::usize idxStop = startIdx;
    for (keel::usize i = startIdx; i < names.size(); ++i) {
        idxStop = i + 1u;
        auto aRes = openAttrOnPayload(loc, names[i].as_ref(), mr);
        if (!aRes.is_ok()) continue;
        Value infoSt = buildAttrInfoStruct(*aRes, mr, "H5A.iterate");
        Value cbArgs[4] = {args[0], Value::fromString(names[i].as_ref(), mr), keel::move(infoSt), cdata};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 4u), 2u, ctx.env);
        if (!cbOuts.empty()) status = cbOuts[0].toScalar();
        if (cbOuts.size() >= 2u) cdata = cbOuts[1];
        if (status < 0.0) throwH5Error("H5A.iterate", "callback returned negative status");
        if (status > 0.0) break;
    }
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxStop), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = keel::move(cdata);
}

void h5a_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5A.close");
    requireValidH5Id(args[0], "H5A.close", H5IdKind::Attr).closeNow();
}

void h5a_read(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 2u, "H5A.read");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.read", H5IdKind::Attr);
    keel::hdf5::Datatype dt = a.attribute.datatype().clone(mr);
    if (args.size() == 2u) {
        bool isDef = false;
        auto req = resolveDatatypeArg(args[1], mr, "H5A.read", &isDef);
        if (!isDef) dt = keel::move(req);
    }
    const auto mDims = cDimsToColMajorDims(a.attribute.dataspace().dims(), mr);
    outs[0] = decodeMemoryElementsToValue(dt, {}, mDims.as_ref(), nullptr, nullptr, &a.attribute,
                                          /*scalarFixedStrAsChar=*/true, mr, "H5A.read");
}

void h5a_write(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    checkH5Nargin(args.size(), 3u, 3u, "H5A.write");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &a = requireValidH5Id(args[0], "H5A.write", H5IdKind::Attr);
    bool isDef = false;
    keel::hdf5::Datatype memDt = resolveDatatypeArg(args[1], mr, "H5A.write", &isDef);
    if (isDef) memDt = a.attribute.datatype().clone(mr);
    const Value &data = args[2];

    if (a.attribute.datatype().is_vlen_string()) {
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
                owned.push_back(requireScalarText(numkit::cells::at(data, i), "H5A.write", "string"));
                refs.push_back(owned.back().as_ref());
            }
        } else if (data.type() == ValueType::CHAR) {
            owned.push_back(data.toString(mr));
            refs.push_back(owned.back().as_ref());
        }
        auto err = a.attribute.write_strings(refs.as_ref());
        if (err.is_err()) throwFromKeelError("H5A.write", err);
        return;
    }

    const keel::usize numel = keel::as<keel::usize>(a.attribute.dataspace().extent_numel().value_or(0u));
    keel::Array<keel::u8> raw(mr);
    encodeValueForWrite(data, memDt, numel, raw, mr, "H5A.write");
    auto err = a.attribute.write_from(memDt, raw.as_ref());
    if (err.is_err()) throwFromKeelError("H5A.write", err);
}

void h5a_delete(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5A.delete");
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.delete");
    const keel::String nm = requireScalarText(args[1], "H5A.delete", "name");
    keel::Error err = keel::Error::ok();
    if (loc.kind == H5IdKind::Dataset) err = loc.dataset.delete_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::Group) err = loc.group.delete_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::Datatype && loc.isCommittedType) err = loc.committedType.delete_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::File) err = loc.fileBox->file.root().delete_attribute(nm.as_ref());
    if (err.is_err()) throwFromKeelError("H5A.delete", err);
}

void h5a_exists(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 2u, 2u, "H5A.exists");
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.exists");
    const keel::String nm = requireScalarText(args[1], "H5A.exists", "name");
    bool ex = false;
    if (loc.kind == H5IdKind::Dataset) ex = loc.dataset.has_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::Group) ex = loc.group.has_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::Datatype && loc.isCommittedType) ex = loc.committedType.has_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::File) ex = loc.fileBox->file.root().has_attribute(nm.as_ref());
    outs[0] = Value::scalar(ex ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5a_get_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 1u, "H5A.get_name");
    checkH5Nargin(args.size(), 1u, 1u, "H5A.get_name");
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.get_name", H5IdKind::Attr);
    outs[0] = Value::fromString(a.attribute.name(), ctx.engine->allocator());
}

void h5a_get_space(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5A.get_space");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.get_space", H5IdKind::Attr);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = a.attribute.dataspace().clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_get_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5A.get_type");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.get_type", H5IdKind::Attr);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = a.attribute.datatype().clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_get_num_attrs(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5A.get_num_attrs");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.get_num_attrs");
    const auto names = listAttrsOnPayload(loc, keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr,
                                          "H5A.get_num_attrs");
    outs[0] = Value::scalar(keel::as<keel::f64>(names.size()), mr);
}

void h5a_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    checkH5Nargin(args.size(), 1u, 1u, "H5A.get_info");
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.get_info", H5IdKind::Attr);
    outs[0] = buildAttrInfoStruct(a.attribute, ctx.engine->allocator(), "H5A.get_info");
}

constexpr BuiltinEntry kH5aEntries[] = {
    {"H5A.create",       &h5a_create},
    {"H5A.open",         &h5a_open},
    {"H5A.open_name",    &h5a_open},
    {"H5A.open_idx",     &h5a_open_idx},
    {"H5A.open_by_name", &h5a_open_by_name},
    {"H5A.open_by_idx",  &h5a_open_by_idx},
    {"H5A.iterate",      &h5a_iterate},
    {"H5A.close",        &h5a_close},
    {"H5A.read",         &h5a_read},
    {"H5A.write",        &h5a_write},
    {"H5A.delete",       &h5a_delete},
    {"H5A.exists",       &h5a_exists},
    {"H5A.get_name",     &h5a_get_name},
    {"H5A.get_space",    &h5a_get_space},
    {"H5A.get_type",     &h5a_get_type},
    {"H5A.get_num_attrs",&h5a_get_num_attrs},
    {"H5A.get_info",     &h5a_get_info},
};

} // namespace

void registerHdf5LowH5a(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kH5aEntries, sizeof(kH5aEntries) / sizeof(kH5aEntries[0])));
}

} // namespace numkit::hdf5::low
