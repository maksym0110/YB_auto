"""Version 2 scene structures, embedded in the delivered reconstructor.

Common scalars and typed ID references share one implementation. Collections
whose construction has special semantics have paired writers and readers.
The reference's public scene/objects fields remain available to official QC.
"""

FEATURE_SCHEMA = 'bingzi.scene-features/1'
FEATURE_CAPABILITIES = ['curves', 'shape_keys', 'mesh_attributes', 'weighted_normals',
                        'shader_node_groups', 'object_constraints', 'nla_clip_tracks',
                        'typed_driver_targets', 'embedded_images', 'pose_edit_state',
                        'text_curves', 'embedded_fonts', 'geometry_node_groups']
_FEATURE_STATE = {}


def _plain(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('包含无效数值')
        return value
    if isinstance(value, bpy.types.ID):
        return {'$ref': _reference(value)}
    if hasattr(value, 'to_dict'):
        return {k: _plain(v) for k, v in value.to_dict().items()}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, '__iter__') or hasattr(value, '__len__'):
        return [_plain(v) for v in value]
    raise ValueError('暂不能保存属性类型 ' + type(value).__name__)


def _tables():
    return {name: getattr(bpy.data, name) for name in
            ('objects', 'meshes', 'curves', 'cameras', 'lights', 'armatures',
             'materials', 'worlds', 'collections', 'node_groups', 'shape_keys', 'images', 'fonts', 'scenes', 'texts')}


def _reference(value):
    if value == bpy.context.scene.collection:
        return {'table': 'collections', 'name': value.name}
    if isinstance(value, bpy.types.NodeTree) and value.is_embedded_data:
        for table in ('materials', 'worlds', 'lights'):
            for owner in getattr(bpy.data, table):
                if getattr(owner, 'node_tree', None) == value:
                    return {'table': 'node_trees', 'owner': {'table': table, 'name': owner.name}}
    for name, table in _tables().items():
        if table.get(value.name) == value:
            return {'table': name, 'name': value.name}
    raise ValueError('工具暂不能保存引用：' + value.name)


def _resolve(ref):
    if ref['table'] == 'node_trees':
        result = _resolve(ref['owner']).node_tree
    else:
        result = _tables()[ref['table']].get(ref['name'])
        root_name = _FEATURE_STATE.get('data', {}).get('collections', {}).get('name', bpy.context.scene.collection.name)
        if result is None and ref['table'] == 'collections' and ref['name'] == root_name:
            result = bpy.context.scene.collection
    if result is None:
        raise ValueError('恢复资料缺少引用：' + str(ref))
    return result


def _unplain(value):
    if isinstance(value, dict):
        if set(value) == {'$ref'}:
            return _resolve(value['$ref'])
        return {k: _unplain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unplain(v) for v in value]
    return value


def _state(st, skip=(), depth=0):
    """Writable values and stable nested RNA structs, with explicit references."""
    result = {'props': props(st, skip), 'ptr': {}, 'nested': {}}
    # The reference codec's global 'mode' skip is appropriate for Object.mode,
    # but would lose e.g. WEIGHTED_NORMAL.mode and geometry node operations.
    for key in ('mode', 'type'):
        prop = st.bl_rna.properties.get(key)
        if prop and not prop.is_readonly and prop.type in SIMPLE and key not in skip:
            result['props'][key] = _plain(getattr(st, key))
    if isinstance(st, bpy.types.Curve):
        # 'dimensions' is derived on Object but a writable mode on Curve.
        result['props']['dimensions'] = st.dimensions
        if st.use_auto_texspace:
            for key in ('texspace_location', 'texspace_size'):
                result['props'].pop(key, None)
    if depth > 5:
        raise ValueError('属性结构嵌套过深：' + st.bl_rna.identifier)
    for p in st.bl_rna.properties:
        key = p.identifier
        if key in SKIP or key in skip or p.type != 'POINTER' or key in ('id_data', 'preview', 'asset_data', 'override_library'):
            continue
        value = getattr(st, key, None)
        if value is None:
            continue
        if (hasattr(value, 'as_pointer') and value.as_pointer() == st.as_pointer()
                and value.bl_rna.identifier == st.bl_rna.identifier):
            # Some nodes expose a read-only alias to themselves (e.g. menu
            # enum_definition). Its real data is in the node's item table.
            continue
        if isinstance(value, bpy.types.ID):
            if not p.is_readonly:
                result['ptr'][key] = _reference(value)
        elif p.is_readonly and hasattr(value, 'bl_rna'):
            # Generated structures with dedicated readers must not be traversed.
            if key not in ('color_ramp', 'mapping', 'interface', 'animation_data'):
                result['nested'][key] = _state(value, depth=depth + 1)
    return result


def _apply(st, record, path):
    bad = setp(st, record.get('props', {}))
    for key, ref in record.get('ptr', {}).items():
        setattr(st, key, _resolve(ref))
    # Some enum options become writable only after the target is connected.
    # Retry only failed values after restoring references; never discard them.
    if bad:
        bad = setp(st, {key: record['props'][key] for key in bad})
    if bad:
        raise ValueError(path + ' 的设置未恢复：' + ', '.join(bad))
    for key, child in record.get('nested', {}).items():
        _apply(getattr(st, key), child, path + '.' + key)


def _custom(st):
    if not hasattr(st, 'keys'):
        return {}
    try:
        keys = list(st.keys())
    except TypeError:
        return {}
    return {k: _plain(st[k]) for k in keys if k != '_RNA_UI'}


def _set_custom(st, values):
    for k, v in values.items():
        st[k] = _unplain(v)


def _dump_fcurves(curves):
    result = []
    for fc in curves:
        if fc.sampled_points:
            raise ValueError('动画曲线包含暂不能完整恢复的采样点：' + fc.data_path)
        result.append({'path': fc.data_path, 'index': fc.array_index,
            'settings': props(fc, ('data_path', 'array_index', 'group', 'color')),
            'group': fc.group.name if fc.group else None,
            'keys': [props(k) for k in fc.keyframe_points],
            'samples': [props(s) for s in fc.sampled_points],
            'modifiers': [_modifier_state(m) for m in fc.modifiers]})
    return result


def _modifier_state(mod):
    result = {'type': mod.type, 'state': _state(mod)}
    if mod.type == 'ENVELOPE':
        result['control_points'] = [props(p) for p in mod.control_points]
    return result


def _restore_fmodifier(collection, item):
    mod = collection.new(item['type'])
    _apply(mod, item['state'], 'animation.modifier')
    for point in item.get('control_points', []):
        target = mod.control_points.add(point['frame'])
        bad = setp(target, point)
        if bad:
            raise ValueError('动画包络点未恢复：' + str(bad))
    return mod


def _fill_fcurves(owner, action, curves):
    for record in curves:
        if hasattr(action, 'fcurve_ensure_for_datablock'):
            fc = action.fcurve_ensure_for_datablock(owner, record['path'], index=record['index'])
        else:
            fc = action.fcurves.new(record['path'], index=record['index'])
        _fill_fcurve(fc, record)


def _fill_fcurve(fc, record):
    if record.get('samples'):
        raise ValueError('采样动画需使用完整关键帧数据，不能静默丢弃采样点')
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(record['keys']))
    for key, data in zip(fc.keyframe_points, record['keys']):
        bad = setp(key, data)
        if bad:
            raise ValueError('动画关键帧未完整恢复：' + str(bad))
    bad = setp(fc, record.get('settings', {}))
    if bad:
        raise ValueError('动画曲线设置未恢复：' + str(bad))
    for mod in list(fc.modifiers):
        fc.modifiers.remove(mod)
    for item in record.get('modifiers', []):
        _restore_fmodifier(fc.modifiers, item)
    fc.update()
    for key, data in zip(fc.keyframe_points, record['keys']):
        # update recalculates automatic handles; retain the exported coordinates.
        for prop in ('handle_left', 'handle_right'):
            if prop in data:
                setattr(key, prop, data[prop])


def _action_curves(action, slot):
    if hasattr(action, 'layers') and slot is not None:
        from bpy_extras import anim_utils
        channelbag = anim_utils.action_get_channelbag_for_slot(action, slot)
        return list(channelbag.fcurves) if channelbag else []
    return list(getattr(action, 'fcurves', []))


def _action_record(action, slot):
    if action is None:
        return None
    return {'name': action.name, 'slot': slot.identifier if slot else None,
            'curves': _dump_fcurves(_action_curves(action, slot))}


def _dump_driver(fc):
    dr = fc.driver
    if dr.type == 'SCRIPTED' and not dr.is_simple_expression:
        raise ValueError('驱动依赖自定义 Python，尚不能独立保存：' + fc.data_path)
    result = _dump_fcurves([fc])[0]
    result['driver'] = {'type': dr.type, 'expression': dr.expression,
        'use_self': dr.use_self, 'variables': []}
    for var in dr.variables:
        targets = []
        for target in var.targets:
            values = props(target, ('id_type',))
            targets.append({'id_type': target.id_type,
                            'id': _reference(target.id) if target.id else None, 'props': values})
        result['driver']['variables'].append({'name': var.name, 'type': var.type, 'targets': targets})
    return result


def _animation(owner):
    ad = getattr(owner, 'animation_data', None)
    if ad is None:
        return None
    tracks = []
    for track in ad.nla_tracks:
        strips = []
        for strip in track.strips:
            if strip.type != 'CLIP':
                raise ValueError(owner.name + ' 含暂不能保存的 NLA 片段类型 ' + strip.type)
            action = _action_record(strip.action, getattr(strip, 'action_slot', None))
            if not action:
                raise ValueError(owner.name + ' 的 NLA 片段缺少动作')
            if strip.modifiers and not hasattr(strip.modifiers, 'new'):
                raise ValueError(owner.name + ' 的 NLA 片段修改器暂不能在后台完整创建；工具尚未支持此结构')
            strips.append({'name': strip.name, 'props': props(strip, ('name', 'type')),
                'action': action, 'fcurves': _dump_fcurves(strip.fcurves),
                'modifiers': [_modifier_state(m) for m in strip.modifiers]})
        tracks.append({'name': track.name, 'props': props(track, ('name',)), 'strips': strips})
    return {'owner': _reference(owner), 'props': props(ad),
            'action': _action_record(ad.action, getattr(ad, 'action_slot', None)),
            'tracks': tracks, 'active_track': ad.nla_tracks.active.name if ad.nla_tracks.active else None,
            'drivers': [_dump_driver(fc) for fc in ad.drivers]}


def _constraint(c):
    result = {'name': c.name, 'type': c.type, 'state': _state(c)}
    if hasattr(c, 'targets'):
        result['targets'] = [_state(t) for t in c.targets]
    return result


def _tree_dependencies(tree, groups, images, fonts=None):
    if tree is None:
        return
    if tree.bl_idname not in ('ShaderNodeTree', 'GeometryNodeTree'):
        raise ValueError('工具暂不能保存节点树类型 ' + tree.bl_idname)
    def resource(value):
        if isinstance(value, bpy.types.Image):
            images[value.name] = value
        elif fonts is not None and isinstance(value, bpy.types.VectorFont):
            fonts[value.name] = value
    for item in tree.interface.items_tree:
        resource(getattr(item, 'default_value', None))
    for node in tree.nodes:
        if node.bl_idname == 'ShaderNodeScript':
            raise ValueError('着色节点依赖外部执行脚本：' + node.name)
        group = getattr(node, 'node_tree', None)
        if group:
            if group.name not in groups:
                groups[group.name] = group
                _tree_dependencies(group, groups, images, fonts)
        for prop in node.bl_rna.properties:
            if prop.type == 'POINTER':
                resource(getattr(node, prop.identifier, None))
        for socket in list(node.inputs) + list(node.outputs):
            resource(getattr(socket, 'default_value', None))


_NODE_ITEMS = {'capture_items': ('socket_type', 'name'),
               'repeat_items': ('socket_type', 'name'),
               'enum_items': ('name',), 'index_switch_items': (),
               'input_items': ('socket_type', 'name'),
               'main_items': ('socket_type', 'name'),
               'generation_items': ('socket_type', 'name')}


def _node_items(node):
    result = {}
    # Simulation/bake nodes carry state outside the graph. A graph alone cannot
    # truthfully reproduce their cached history, even when currently muted.
    if node.bl_idname in ('GeometryNodeSimulationInput', 'GeometryNodeSimulationOutput', 'GeometryNodeBake'):
        raise ValueError('几何节点依赖模拟或烘焙缓存，暂不能独立保存：' + node.name)
    if node.bl_idname.startswith('GeometryNodeImport'):
        raise ValueError('几何节点需要从外部文件读取模型或数据，暂不能只靠 JSON 独立恢复：' + node.name)
    for prop in node.bl_rna.properties:
        if (prop.type == 'STRING' and prop.subtype in ('FILE_PATH', 'DIR_PATH')
                and getattr(node, prop.identifier, '')):
            raise ValueError('节点仍依赖外部文件，需要先补齐嵌入支持：' + node.name)
    for prop in node.bl_rna.properties:
        if prop.type != 'COLLECTION' or prop.identifier in ('inputs', 'outputs', 'internal_links', 'panel_states'):
            continue
        key = prop.identifier
        collection = getattr(node, key)
        if key not in _NODE_ITEMS:
            if len(collection):
                raise ValueError('节点含尚未支持的集合数据：' + node.name + '/' + key)
            continue
        result[key] = []
        for item in collection:
            record = {'name': getattr(item, 'name', None), 'state': _state(item)}
            values = dict(record['state']['props'], name=record['name'])
            if key == 'capture_items':
                values['socket_type'] = {'FLOAT_VECTOR': 'VECTOR', 'FLOAT_COLOR': 'RGBA',
                                         'QUATERNION': 'ROTATION', 'FLOAT4X4': 'MATRIX'}.get(item.data_type, item.data_type)
            record['create'] = [values[k] for k in _NODE_ITEMS[key]]
            result[key].append(record)
    return result


def _restore_node_items(node, records):
    for key, items in records.items():
        if key not in _NODE_ITEMS or not hasattr(node, key):
            raise ValueError('节点集合不匹配：' + node.name + '/' + key)
        collection = getattr(node, key)
        collection.clear()
        for record in items:
            target = collection.new(*record['create'])
            _apply(target, record['state'], node.name + '/' + key)


def _set_socket(socket, value, label):
    try:
        value = _unplain(value)
        if isinstance(socket.default_value, mathutils.Matrix) and isinstance(value, list):
            value = mathutils.Matrix(value)
        socket.default_value = value
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError('节点接口值无法恢复：' + label) from exc


def _has_reference(value):
    if isinstance(value, dict):
        return '$ref' in value or any(_has_reference(v) for v in value.values())
    return isinstance(value, list) and any(_has_reference(v) for v in value)


def _interface(tree):
    result = []
    items = list(tree.interface.items_tree)
    for item in items:
        entry = {'type': item.item_type, 'name': item.name,
                 'parent': items.index(item.parent) if item.parent in items else None}
        if item.item_type == 'SOCKET':
            entry.update(socket_type=item.socket_type, in_out=item.in_out,
                         identifier=item.identifier,
                         state=_state(item, ('name', 'socket_type', 'in_out', 'parent', 'identifier')))
        else:
            entry['state'] = _state(item, ('name', 'parent'))
            if hasattr(item, 'identifier'):
                entry['identifier'] = item.identifier
        result.append(entry)
    return result


def feature_dump_tree(nt):
    if nt is None:
        return None
    # Preserve the sample's public nodes/links representation and add typed data.
    nodes = []
    for node in nt.nodes:
        entry = {'id': node.bl_idname, 'name': node.name, 'label': node.label,
                 'loc': list(node.location), 'mute': node.mute,
                 'props': props(node, ('location', 'width', 'height', 'hide', 'mute', 'label', 'color',
                                      'use_custom_color', 'parent')),
                 'state': _state(node, ('parent', 'paired_output')),
                 'custom': _custom(node), 'items': _node_items(node),
                 'paired_output': node.paired_output.name if getattr(node, 'paired_output', None) else None,
                 'parent': node.parent.name if node.parent else None,
                 'in': [[i, s.identifier, _plain(sock_val(s))] for i, s in enumerate(node.inputs)
                        if hasattr(s, 'default_value')],
                 'out': [[i, s.identifier, _plain(sock_val(s))] for i, s in enumerate(node.outputs)
                         if hasattr(s, 'default_value')]}
        ramp = getattr(node, 'color_ramp', None)
        if ramp:
            entry['ramp'] = {'props': props(ramp), 'elements': [props(e) for e in ramp.elements]}
        mapping = getattr(node, 'mapping', None)
        if mapping and hasattr(mapping, 'curves'):
            entry['mapping'] = {'props': props(mapping),
                                'curves': [[props(p) for p in c.points] for c in mapping.curves]}
        nodes.append(entry)
    return {'nodes': nodes,
            'links': [[l.from_node.name, list(l.from_node.outputs).index(l.from_socket),
                       l.to_node.name, list(l.to_node.inputs).index(l.to_socket)] for l in nt.links],
            'link_order': [l.multi_input_sort_id for l in nt.links],
            'link_mute': [l.is_muted for l in nt.links]}


def _node_state_early(node, entry):
    state = entry['state']
    # Group sockets must exist before assigning their defaults and links.
    group = state.get('ptr', {}).get('node_tree')
    if group:
        node.node_tree = _resolve(group)
    bad = setp(node, state.get('props', {}))
    if bad:
        raise ValueError('节点设置未恢复 ' + node.name + ': ' + str(bad))
    for key, ref in state.get('ptr', {}).items():
        if ref['table'] in ('node_groups', 'images'):
            setattr(node, key, _resolve(ref))
        else:
            _FEATURE_STATE['deferred'].append((node, key, ref))
    for key, record in state.get('nested', {}).items():
        _apply(getattr(node, key), record, node.name + '.' + key)


def feature_load_tree(nt, data):
    if not data or not data['nodes'] or 'state' not in data['nodes'][0]:
        return _FEATURE_STATE['legacy_load_tree'](nt, data)
    nt.nodes.clear()
    by = {}
    for entry in data['nodes']:
        node = nt.nodes.new(entry['id'])
        node.name, node.label, node.location, node.mute = entry['name'], entry['label'], entry['loc'], entry['mute']
        _node_state_early(node, entry)
        _restore_node_items(node, entry.get('items', {}))
        bad = setp(node, entry['state']['props'])
        if bad:
            raise ValueError('节点设置未恢复：' + node.name + ': ' + str(bad))
        _FEATURE_STATE['custom_deferred'].append((node, entry.get('custom', {})))
        by[entry['name']] = node
    # Repeat-zone inputs acquire their sockets only after pairing. Dynamic item
    # lists likewise precede socket defaults and links, independently of order.
    for entry in data['nodes']:
        if entry.get('paired_output'):
            by[entry['name']].pair_with_output(by[entry['paired_output']])
    for entry in data['nodes']:
        node = by[entry['name']]
        if 'ramp' in entry:
            ramp = node.color_ramp
            setp(ramp, entry['ramp']['props'])
            while len(ramp.elements) > 1:
                ramp.elements.remove(ramp.elements[-1])
            for i, rec in enumerate(entry['ramp']['elements']):
                target = ramp.elements[0] if i == 0 else ramp.elements.new(rec['position'])
                setp(target, rec)
        if 'mapping' in entry:
            mapping = node.mapping
            setp(mapping, entry['mapping']['props'])
            for curve, points in zip(mapping.curves, entry['mapping']['curves']):
                while len(curve.points) > 2:
                    curve.points.remove(curve.points[-1])
                for i, rec in enumerate(points):
                    target = curve.points[i] if i < 2 else curve.points.new(*rec['location'])
                    setp(target, rec)
            mapping.update()
        for side in ('in', 'out'):
            sockets = node.inputs if side == 'in' else node.outputs
            for index, identifier, value in entry[side]:
                # Group identifiers may be renumbered by Blender. Order is kept.
                if index >= len(sockets):
                    raise ValueError('节点接口数量不匹配：' + node.name)
                if _has_reference(value):
                    _FEATURE_STATE['socket_deferred'].append((sockets[index], value, node.name + '/' + identifier))
                elif value is not None:
                    _set_socket(sockets[index], value, node.name + '/' + identifier)
    for entry in data['nodes']:
        if entry.get('parent'):
            by[entry['name']].parent = by[entry['parent']]
            by[entry['name']].location = entry['loc']
    ordered = {}
    for i, (a, ai, b, bi) in enumerate(data['links']):
        link = nt.links.new(by[a].outputs[ai], by[b].inputs[bi])
        if link.to_socket.is_multi_input:
            key = (b, bi)
            ordered.setdefault(key, []).append((link, data.get('link_order', [])[i] if 'link_order' in data else i))
        if i < len(data.get('link_mute', [])) and data['link_mute'][i]:
            if link.bl_rna.properties['is_muted'].is_readonly:
                raise ValueError('当前 Blender 不能恢复静音的节点连接')
            link.is_muted = True
    for links in ordered.values():
        desired = [link for link, rank in sorted(links, key=lambda item: item[1])]
        for index, link in enumerate(desired):
            current = sorted((l for l, _ in links), key=lambda l: l.multi_input_sort_id)
            if current[index] != link:
                link.swap_multi_input_sort_id(current[index])


def _mesh_record(mesh):
    attributes = []
    # Topology is represented explicitly by the reference format.
    topology = {'position', '.edge_verts', '.corner_vert', '.corner_edge'}
    for attr in mesh.attributes:
        if attr.name in topology:
            continue
        entries = []
        for value in attr.data:
            choices = [p.identifier for p in value.bl_rna.properties if p.identifier != 'rna_type'
                       and p.type in SIMPLE and not p.is_readonly]
            # color_srgb is a second representation, not a separate field.
            if 'color' in choices:
                choices = ['color']
            entries.append({key: _plain(getattr(value, key)) for key in choices})
        attributes.append({'name': attr.name, 'type': attr.data_type, 'domain': attr.domain, 'values': entries})
    return {'attributes': attributes, 'custom': _custom(mesh),
            'normals': [list(n.vector) for n in mesh.corner_normals] if mesh.has_custom_normals else None}


def _curve_record(curve):
    result = {'type': 'FONT' if isinstance(curve, bpy.types.TextCurve) else 'CURVE',
              'state': _state(curve, ('shape_keys',)), 'custom': _custom(curve),
              'materials': [m.name if m else None for m in curve.materials], 'splines': []}
    if isinstance(curve, bpy.types.TextCurve):
        result['text'] = {'boxes': [props(box) for box in curve.text_boxes],
                          'format': [props(character) for character in curve.body_format]}
    for spline in curve.splines:
        # NURBS order fields are inactive for Bezier/Poly; Blender clamps stale
        # defaults when written. Soft-body weights have no effect without the
        # simulation modifier, which is explicitly outside this codec's scope.
        skip = ('order_u', 'order_v') if spline.type != 'NURBS' else ('order_v',)
        result['splines'].append({'type': spline.type, 'props': props(spline, skip),
            'points': [props(p, ('weight_softbody',)) for p in spline.points],
            'bezier_points': [props(p, ('weight_softbody',)) for p in spline.bezier_points]})
    return result


def _font_record(font):
    if font.filepath == '<builtin>':
        return {'builtin': True}
    if font.packed_file:
        raw = bytes(font.packed_file.data)
    else:
        path = bpy.path.abspath(font.filepath, library=font.library)
        if not os.path.isfile(path):
            raise ValueError('缺少文字使用的字体：' + font.name)
        with open(path, 'rb') as stream:
            raw = stream.read()
    return {'builtin': False, 'bytes': base64.b64encode(zlib.compress(raw, 6)).decode(),
            'suffix': os.path.splitext(font.filepath)[1] or '.ttf'}


def _allocate_fonts(records, out):
    import hashlib
    for name, record in records.items():
        if record['builtin']:
            holder = bpy.data.curves.new('__font_loader', 'FONT')
            font = holder.font
            bpy.data.curves.remove(holder)
        else:
            raw = zlib.decompress(base64.b64decode(record['bytes'], validate=True))
            suffix = record['suffix']
            if any(c in suffix for c in ('/', '\\', ':', '\x00')):
                raise ValueError('字体扩展名不正确')
            directory = os.path.join(os.path.dirname(os.path.abspath(out)), 'reconstruction_assets')
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, hashlib.sha256(raw).hexdigest() + suffix)
            if os.path.exists(path):
                with open(path, 'rb') as stream:
                    if stream.read() != raw:
                        raise ValueError('字体资源不能覆盖现有文件')
            else:
                with open(path, 'xb') as stream:
                    stream.write(raw)
            font = bpy.data.fonts.load(path)
            font.pack()
        if font.name != name:
            font.name = name


def _font_boxes(curve, records):
    if not records:
        raise ValueError('文字布局缺少文本框')
    if len(records) > 1:
        # TextCurve has no text_boxes.new API. Use a short-lived visible object
        # before real objects/collection visibility are installed.
        holder = bpy.data.objects.new('__text_box_loader', curve)
        bpy.context.scene.collection.objects.link(holder)
        old_active = bpy.context.view_layer.objects.active
        try:
            bpy.context.view_layer.objects.active = holder
            with bpy.context.temp_override(object=holder, active_object=holder):
                while len(curve.text_boxes) < len(records):
                    bpy.ops.font.textbox_add()
        finally:
            bpy.data.objects.remove(holder, do_unlink=True)
            bpy.context.view_layer.objects.active = old_active
    if len(curve.text_boxes) != len(records):
        raise ValueError('文字文本框数量无法恢复')
    for box, item in zip(curve.text_boxes, records):
        bad = setp(box, item)
        if bad:
            raise ValueError('文字布局未恢复：' + str(bad))


def _modifier_record(obj, mod):
    if mod.type in ('CLOTH', 'SOFT_BODY', 'FLUID', 'PARTICLE_SYSTEM', 'OCEAN', 'DYNAMIC_PAINT'):
        raise ValueError('修改器 ' + mod.type + ' 需要专用数据或缓存，尚不能完整保存')
    if mod.type == 'MESH_CACHE' and not os.path.isfile(bpy.path.abspath(mod.filepath)):
        raise ValueError('缺少动画缓存 ' + mod.filepath)
    collections = [p.identifier for p in mod.bl_rna.properties if p.type == 'COLLECTION'
                   and len(getattr(mod, p.identifier)) and not (mod.type == 'NODES' and p.identifier in ('panels', 'node_warnings'))]
    if collections:
        if mod.type == 'NODES' and 'bakes' in collections:
            raise ValueError('几何节点包含模拟或烘焙缓存，当前工具还不能完整保存这些缓存')
        raise ValueError('修改器集合尚不能完整保存：' + ', '.join(collections))
    return {'name': mod.name, 'type': mod.type, 'state': _state(mod), 'custom': _custom(mod),
            'panels': [props(p) for p in getattr(mod, 'panels', ())] if mod.type == 'NODES' else []}


def _key_record(obj):
    key = obj.data.shape_keys
    blocks = []
    for block in key.key_blocks:
        blocks.append({'name': block.name, 'state': _state(block, ('relative_key',)),
                       'relative_key': block.relative_key.name,
                       'points': [props(point) for point in block.data]})
    return {'name': key.name, 'owner': obj.name, 'data': _reference(obj.data),
            'state': _state(key, ('user', 'reference_key')), 'custom': _custom(key), 'blocks': blocks}


def _image_record(image):
    if image.source not in ('FILE', 'GENERATED'):
        raise ValueError('暂不能独立保存图像资源类型 ' + image.source + ': ' + image.name)
    result = {'props': props(image, ('filepath', 'filepath_raw', 'source', 'type', 'use_generated_float')),
              'colorspace': props(image.colorspace_settings), 'source': image.source}
    if image.source == 'GENERATED':
        result.update(size=list(image.size), pixels=list(image.pixels[:]),
                      float_buffer=image.is_float, alpha=image.channels == 4)
    else:
        packed = image.packed_file
        path = bpy.path.abspath(image.filepath, library=image.library)
        if packed:
            raw = bytes(packed.data)
        elif os.path.isfile(path):
            with open(path, 'rb') as stream:
                raw = stream.read()
        else:
            raise ValueError('缺少图像资源：' + image.name + ' (' + path + ')')
        suffix = os.path.splitext(image.filepath)[1] or '.bin'
        result.update(bytes=base64.b64encode(zlib.compress(raw, 6)).decode(), suffix=suffix)
    return result


def feature_export():
    sc = bpy.context.scene
    groups, images, fonts = {}, {}, {}
    for material in bpy.data.materials:
        if material.users and material.use_nodes:
            _tree_dependencies(material.node_tree, groups, images, fonts)
    for light in bpy.data.lights:
        if light.users and light.use_nodes:
            _tree_dependencies(light.node_tree, groups, images, fonts)
    if sc.world and sc.world.use_nodes:
        _tree_dependencies(sc.world.node_tree, groups, images, fonts)
    result = {'schema': FEATURE_SCHEMA, 'capabilities': FEATURE_CAPABILITIES,
              'curves': {}, 'shape_keys': {}, 'meshes': {}, 'objects': {},
              'node_groups': {}, 'images': {}, 'fonts': {}, 'animations': [], 'data_states': []}
    result['scene_custom'] = _custom(sc)
    owners = set(sc.objects)
    for obj in sc.objects:
        if obj.type not in ('MESH', 'CURVE', 'FONT', 'ARMATURE', 'CAMERA', 'LIGHT', 'EMPTY'):
            raise ValueError(obj.name + ': 工具暂不能保存物体类型 ' + obj.type)
        if obj.instance_type != 'NONE':
            raise ValueError(obj.name + ': 实例需要完整的实例数据支持')
        if obj.data:
            owners.add(obj.data)
        if obj.type in ('CURVE', 'FONT'):
            result['curves'][obj.data.name] = _curve_record(obj.data)
            if obj.type == 'FONT':
                for key in ('font', 'font_bold', 'font_italic', 'font_bold_italic'):
                    font = getattr(obj.data, key)
                    if font:
                        result['fonts'][font.name] = _font_record(font)
        if obj.type == 'MESH':
            result['meshes'][obj.data.name] = _mesh_record(obj.data)
        if obj.type in ('MESH', 'CURVE') and obj.data.shape_keys:
            result['shape_keys'][obj.data.shape_keys.name] = _key_record(obj)
            owners.add(obj.data.shape_keys)
        modifiers = []
        for mod in obj.modifiers:
            if mod.type == 'NODES' and mod.node_group:
                group = mod.node_group
                groups[group.name] = group
                _tree_dependencies(group, groups, images, fonts)
            modifiers.append(_modifier_record(obj, mod))
        result['objects'][obj.name] = {'custom': _custom(obj), 'modifiers': modifiers,
            'constraints': [_constraint(c) for c in obj.constraints],
            'pose_constraints': {pb.name: [_constraint(c) for c in pb.constraints]
                                 for pb in obj.pose.bones} if obj.type == 'ARMATURE' else {},
            'pose_state': {pb.name: {'props': props(pb, ('head', 'tail', 'matrix')),
                                     'custom': _custom(pb)}
                           for pb in obj.pose.bones} if obj.type == 'ARMATURE' else {},
            'bone_custom': {bone.name: _custom(bone) for bone in obj.data.bones}
                           if obj.type == 'ARMATURE' else {}}
    for group in groups.values():
        result['node_groups'][group.name] = {'type': group.bl_idname, 'props': props(group),
            'interface': _interface(group), 'tree': feature_dump_tree(group), 'custom': _custom(group)}
        owners.add(group)
    for image in images.values():
        result['images'][image.name] = _image_record(image)
    for font in fonts.values():
        result['fonts'][font.name] = _font_record(font)
    for material in bpy.data.materials:
        if material.users:
            owners.add(material)
            if material.use_nodes:
                owners.add(material.node_tree)
    for light in bpy.data.lights:
        if light.users and light.use_nodes:
            owners.add(light.node_tree)
    owners.add(sc)
    if sc.world:
        owners.add(sc.world)
        if sc.world.use_nodes:
            owners.add(sc.world.node_tree)
    for owner in sorted(owners, key=lambda x: (x.bl_rna.identifier, x.name)):
        anim = _animation(owner)
        if anim:
            result['animations'].append(anim)
        if isinstance(owner, (bpy.types.Camera, bpy.types.Light, bpy.types.Material, bpy.types.World, bpy.types.Armature)):
            result['data_states'].append({'owner': _reference(owner), 'state': _state(owner), 'custom': _custom(owner)})
    _check_feature_references(result)
    return {'version': 2, 'extensions': result}


def _check_feature_references(feature):
    sc = bpy.context.scene
    allowed = {'objects': {o.name for o in sc.objects},
               'meshes': {o.data.name for o in sc.objects if o.type == 'MESH'},
               'curves': set(feature['curves']), 'shape_keys': set(feature['shape_keys']),
               'cameras': {c.name for c in bpy.data.cameras if c.users},
               'lights': {l.name for l in bpy.data.lights if l.users},
               'armatures': {o.data.name for o in sc.objects if o.type == 'ARMATURE'},
               'materials': {m.name for m in bpy.data.materials if m.users},
               'worlds': {sc.world.name} if sc.world else set(),
               'collections': {c.name for c in bpy.data.collections} | {sc.collection.name},
               'node_groups': set(feature['node_groups']), 'images': set(feature['images']),
               'fonts': set(feature.get('fonts', {})), 'scenes': {sc.name},
               'texts': {text.name for text in bpy.data.texts}}
    for obj in sc.objects:
        if obj.type == 'ARMATURE':
            allowed['objects'].update(pb.custom_shape.name for pb in obj.pose.bones if pb.custom_shape)
    def check_ref(ref):
        if ref['table'] == 'node_trees':
            check_ref(ref['owner'])
        elif ref['table'] not in allowed or ref['name'] not in allowed[ref['table']]:
            raise ValueError('当前交付场景缺少被引用资源：' + str(ref))
    def visit(value, custom=False):
        if isinstance(value, dict):
            if set(value) == {'$ref'}:
                check_ref(value['$ref'])
            elif not custom and 'table' in value and ('name' in value or 'owner' in value):
                check_ref(value)
            else:
                for key, item in value.items():
                    visit(item, custom or key in ('custom', 'scene_custom', 'bone_custom'))
        elif isinstance(value, list):
            for item in value:
                visit(item, custom)
    visit(feature)


def feature_audit():
    bad = []
    if bpy.data.libraries:
        bad.extend('工程仍依赖链接库：' + lib.filepath for lib in bpy.data.libraries)
    sc = bpy.context.scene
    if sc.sequence_editor and len(getattr(sc.sequence_editor, 'strips_all', [])):
        bad.append('工程的视频编辑序列尚不能完整保存')
    compositor = getattr(sc, 'compositing_node_group', None) or getattr(sc, 'node_tree', None)
    if compositor and sc.render.use_compositing and len(compositor.nodes) > 2:
        bad.append('工程的合成节点尚不能完整保存')
    def check(label, operation):
        try:
            operation()
        except (ValueError, TypeError, AttributeError, RuntimeError) as exc:
            bad.append(label + '：' + str(exc))
    owners = set(sc.objects) | {sc}
    groups, images, fonts = {}, {}, {}
    for obj in sc.objects:
        if obj.type not in ('MESH', 'CURVE', 'FONT', 'ARMATURE', 'CAMERA', 'LIGHT', 'EMPTY'):
            bad.append(obj.name + '：暂不能完整保存物体类型 ' + obj.type)
        if obj.instance_type != 'NONE':
            bad.append(obj.name + '：实例数据尚不能完整保存')
        if obj.data:
            owners.add(obj.data)
        for mod in obj.modifiers:
            check(obj.name + '/' + mod.name, lambda mod=mod, obj=obj: _modifier_record(obj, mod))
            if mod.type == 'NODES' and mod.node_group:
                groups[mod.node_group.name] = mod.node_group
                check(obj.name + '/几何节点', lambda mod=mod: _tree_dependencies(mod.node_group, groups, images, fonts))
        if obj.type in ('CURVE', 'FONT'):
            check(obj.name + '/曲线', lambda obj=obj: _curve_record(obj.data))
        if obj.type in ('MESH', 'CURVE') and obj.data.shape_keys:
            owners.add(obj.data.shape_keys)
            check(obj.name + '/形态键', lambda obj=obj: _key_record(obj))
    for table in (bpy.data.materials, bpy.data.lights, ([sc.world] if sc.world else [])):
        for owner in table:
            if owner.users:
                owners.add(owner)
                if getattr(owner, 'use_nodes', False):
                    owners.add(owner.node_tree)
                    check(owner.name + '/节点', lambda owner=owner: _tree_dependencies(owner.node_tree, groups, images, fonts))
    for group in list(groups.values()):
        owners.add(group)
        check(group.name + '/节点组', lambda group=group: feature_dump_tree(group))
    for image in images.values():
        check(image.name + '/图像', lambda image=image: _image_record(image))
    for font in fonts.values():
        check(font.name + '/字体', lambda font=font: _font_record(font))
    for owner in sorted(owners, key=lambda x: (x.bl_rna.identifier, x.name)):
        check(owner.name + '/动画', lambda owner=owner: _animation(owner))
    if not bad:
        check('独立恢复资料', feature_export)
    return list(dict.fromkeys(bad))


def feature_allocate(data, out):
    _FEATURE_STATE['data'] = data
    _FEATURE_STATE['deferred'] = []
    _FEATURE_STATE['actions'] = {}
    _FEATURE_STATE['interfaces'] = []
    _FEATURE_STATE['socket_maps'] = {}
    _FEATURE_STATE['socket_deferred'] = []
    _FEATURE_STATE['custom_deferred'] = []
    feature = data.get('extensions')
    if not feature:
        return
    if feature.get('schema') != FEATURE_SCHEMA or data.get('version') != 2:
        raise ValueError('恢复资料版本不匹配')
    _allocate_fonts(feature.get('fonts', {}), out)
    for name, item in feature['images'].items():
        if item['source'] == 'GENERATED':
            image = bpy.data.images.new(name, *item['size'], alpha=item['alpha'], float_buffer=item['float_buffer'])
            image.pixels[:] = item['pixels']
            image.pack()
        else:
            import hashlib
            raw = zlib.decompress(base64.b64decode(item['bytes']))
            suffix = item['suffix']
            if '/' in suffix or '\\' in suffix or ':' in suffix:
                raise ValueError('图像扩展名不正确')
            directory = os.path.join(os.path.dirname(os.path.abspath(out)), 'reconstruction_assets')
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, hashlib.sha256(raw).hexdigest() + suffix)
            with open(path, 'wb') as stream:
                stream.write(raw)
            image = bpy.data.images.load(path, check_existing=False)
            image.name = name
            image.pack()
        bad = setp(image, item['props']) + setp(image.colorspace_settings, item['colorspace'])
        if bad:
            raise ValueError('图像设置未恢复：' + str(bad))
    for name, item in feature['node_groups'].items():
        group = bpy.data.node_groups.new(name, item['type'])
        bad = setp(group, item['props'])
        if bad:
            raise ValueError('节点组设置未恢复：' + name + ': ' + str(bad))
        interfaces = []
        socket_map = _FEATURE_STATE['socket_maps'][name] = {}
        for record in item['interface']:
            parent = interfaces[record['parent']] if record['parent'] is not None else None
            if record['type'] == 'PANEL':
                interface = group.interface.new_panel(record['name'])
                if 'identifier' in record:
                    old = str(record['identifier']);new = str(interface.identifier)
                    socket_map[old if old.startswith('Panel_') else 'Panel_' + old] = new if new.startswith('Panel_') else 'Panel_' + new
                if parent is not None:
                    position = sum(i.parent == parent for i in group.interface.items_tree)
                    group.interface.move_to_parent(interface, parent, position)
            else:
                interface = group.interface.new_socket(record['name'], in_out=record['in_out'],
                    socket_type=record['socket_type'], parent=parent)
                socket_map[record['identifier']] = interface.identifier
            interfaces.append(interface)
            _FEATURE_STATE['interfaces'].append((interface, record['state']))
            # Scalar defaults are available before creating any group instance.
            bad = setp(interface, record['state']['props'])
            if bad:
                raise ValueError('节点组接口设置未恢复：' + str(bad))
        _FEATURE_STATE['custom_deferred'].append((group, item['custom']))
    # All group containers/interfaces exist before nested nodes are created.
    for name, item in feature['node_groups'].items():
        feature_load_tree(bpy.data.node_groups[name], item['tree'])
    for name, item in feature['curves'].items():
        curve = bpy.data.curves.new(name, item.get('type', 'CURVE'))
        curve.dimensions = item['state']['props']['dimensions']
        bad = setp(curve, item['state']['props'])
        if bad:
            raise ValueError('曲线设置未恢复：' + str(bad))
        if item.get('type') == 'FONT':
            _font_boxes(curve, item['text']['boxes'])
        for record in item['splines']:
            spline = curve.splines.new(record['type'])
            values = record['bezier_points'] if record['type'] == 'BEZIER' else record['points']
            points = spline.bezier_points if record['type'] == 'BEZIER' else spline.points
            if values:
                points.add(len(values) - 1)
            # Point count and coordinates precede spline order and automatic handles.
            for point, value in zip(points, values):
                if 'co' in value:
                    point.co = value['co']
            for point, value in zip(points, values):
                bad = setp(point, value)
                if bad:
                    raise ValueError('曲线控制点未恢复：' + str(bad))
            bad = setp(spline, record['props'])
            if bad:
                raise ValueError('曲线样条未恢复：' + str(bad))


def feature_meshes_and_keys(data, obs):
    feature = data.get('extensions')
    if not feature:
        return
    for name, item in feature['meshes'].items():
        mesh = bpy.data.meshes[name]
        for record in item['attributes']:
            attr = mesh.attributes.get(record['name'])
            if attr is None:
                attr = mesh.attributes.new(record['name'], record['type'], record['domain'])
            if attr.data_type != record['type'] or attr.domain != record['domain'] or len(attr.data) != len(record['values']):
                raise ValueError('网格属性类型或数量不一致：' + name + '/' + record['name'])
            for target, value in zip(attr.data, record['values']):
                bad = setp(target, value)
                if bad:
                    raise ValueError('网格属性未恢复：' + str(bad))
        if item['normals'] is not None:
            mesh.normals_split_custom_set(item['normals'])
        _set_custom(mesh, item['custom'])
    for name, item in feature['curves'].items():
        curve = bpy.data.curves[name]
        _apply(curve, item['state'], 'curves.' + name)
        if item.get('type') == 'FONT':
            if len(curve.body_format) != len(item['text']['format']):
                raise ValueError('文字字符数量无法恢复：' + name)
            for character, state in zip(curve.body_format, item['text']['format']):
                bad = setp(character, state)
                if bad:
                    raise ValueError('文字字符样式未恢复：' + str(bad))
        for material in item['materials']:
            curve.materials.append(bpy.data.materials.get(material) if material else None)
        _set_custom(curve, item['custom'])
    for name, item in feature['shape_keys'].items():
        owner = obs[item['owner']]
        for record in item['blocks']:
            owner.shape_key_add(name=record['name'], from_mix=False)
        keys = owner.data.shape_keys
        keys.name = name
        _apply(keys, item['state'], 'shape_keys.' + name)
        _set_custom(keys, item['custom'])
        for record in item['blocks']:
            block = keys.key_blocks[record['name']]
            if len(block.data) != len(record['points']):
                raise ValueError('形态键坐标数量与模型不同：' + name)
            _apply(block, record['state'], 'shape_keys.' + name + '.' + block.name)
            for point, value in zip(block.data, record['points']):
                bad = setp(point, value)
                if bad:
                    raise ValueError('形态键坐标未恢复：' + str(bad))
        for record in item['blocks']:
            keys.key_blocks[record['name']].relative_key = keys.key_blocks[record['relative_key']]


def _restore_constraints(collection, records):
    for constraint in list(collection):
        collection.remove(constraint)
    for record in records:
        constraint = collection.new(record['type'])
        constraint.name = record['name']
        for target in record.get('targets', []):
            _apply(constraint.targets.new(), target, constraint.name + '.targets')
        _apply(constraint, record['state'], constraint.name)


def _restore_action(owner, record):
    if record is None:
        return None, None
    cache = _FEATURE_STATE['actions']
    key = (record['name'], record['slot'])
    if key in cache:
        return cache[key]
    action = bpy.data.actions.get(record['name']) or bpy.data.actions.new(record['name'])
    ad = owner.animation_data_create()
    old_action, old_slot = ad.action, getattr(ad, 'action_slot', None)
    try:
        ad.action = action
        # A fresh slot is needed for different original slots in one action.
        if hasattr(action, 'slots'):
            slot = action.slots.new(id_type=owner.id_type, name=owner.name)
            ad.action_slot = slot
        _fill_fcurves(owner, action, record['curves'])
        slot = getattr(ad, 'action_slot', None)
        cache[key] = (action, slot)
    finally:
        ad.action = old_action
        if old_action and old_slot:
            ad.action_slot = old_slot
    return cache[key]


def _restore_animation(record):
    owner = _resolve(record['owner'])
    owner.animation_data_clear()
    ad = owner.animation_data_create()
    action, slot = _restore_action(owner, record['action'])
    ad.action = action
    if action and slot:
        ad.action_slot = slot
    for item in record['tracks']:
        track = ad.nla_tracks.new()
        track.name = item['name']
        for strip_rec in item['strips']:
            act, strip_slot = _restore_action(owner, strip_rec['action'])
            strip = track.strips.new(strip_rec['name'], int(strip_rec['props']['frame_start']), act)
            if strip_slot:
                strip.action_slot = strip_slot
            bad = setp(strip, strip_rec['props'])
            if bad:
                raise ValueError('NLA 片段设置未恢复：' + str(bad))
            for fc_rec in strip_rec['fcurves']:
                fc = next((f for f in strip.fcurves if f.data_path == fc_rec['path'] and f.array_index == fc_rec['index']), None)
                if fc is None:
                    strip.keyframe_insert(fc_rec['path'])
                    fc = next(f for f in strip.fcurves if f.data_path == fc_rec['path'] and f.array_index == fc_rec['index'])
                _fill_fcurve(fc, fc_rec)
            for rec in strip_rec['modifiers']:
                _restore_fmodifier(strip.modifiers, rec)
        bad = setp(track, item['props'])
        if bad:
            raise ValueError('NLA 轨道设置未恢复：' + str(bad))
    if record['active_track']:
        ad.nla_tracks.active = ad.nla_tracks.get(record['active_track'])
    bad = setp(ad, record['props'])
    if bad:
        raise ValueError('动画设置未恢复：' + str(bad))
    for item in record['drivers']:
        fc = owner.driver_add(item['path'], item['index']) if _is_array(owner, item['path']) else owner.driver_add(item['path'])
        dr = fc.driver
        dr.type, dr.expression, dr.use_self = item['driver']['type'], item['driver']['expression'], item['driver']['use_self']
        for variable in list(dr.variables):
            dr.variables.remove(variable)
        for rec in item['driver']['variables']:
            var = dr.variables.new()
            var.name, var.type = rec['name'], rec['type']
            for target, target_rec in zip(var.targets, rec['targets']):
                if var.type in ('SINGLE_PROP', 'CONTEXT_PROP'):
                    target.id_type = target_rec['id_type']
                if target_rec['id']:
                    target.id = _resolve(target_rec['id'])
                target_props = dict(target_rec['props'])
                if target.id and 'data_path' in target_props:
                    target_props['data_path'] = _remap_modifier_path(target.id, target_props['data_path'])
                bad = setp(target, target_props)
                if bad:
                    raise ValueError('驱动引用设置未恢复：' + str(bad))
        _fill_fcurve(fc, item)


def _modifier_socket_keys(modifier):
    group = getattr(modifier, 'node_group', None)
    return _FEATURE_STATE['socket_maps'].get(group.name, {}) if group else {}


def _remap_modifier_path(owner, path):
    if not isinstance(owner, bpy.types.Object):
        return path
    quote = bpy.utils.escape_identifier
    for mod in owner.modifiers:
        for old, new in _modifier_socket_keys(mod).items():
            prefix = 'modifiers["' + quote(mod.name) + '"]["'
            for suffix in ('', '_use_attribute', '_attribute_name'):
                path = path.replace(prefix + quote(old + suffix) + '"]',
                                    prefix + quote(new + suffix) + '"]')
            for side in ('inputs', 'outputs', 'panels'):
                prefix = 'modifiers["' + quote(mod.name) + '"].properties.' + side + '.'
                path = path.replace(prefix + old + '.', prefix + new + '.')
                if old.startswith('Panel_') and path == prefix + 'open_' + old[6:]:
                    path = prefix + 'open_' + new[6:]
    return path


def _remap_modifier_state(modifier, state):
    # Blender 5.2+ exposes node inputs as nested RNA structures. Older runtimes
    # use modifier ID properties. Keep both forms and map the same interface.
    import copy
    state = copy.deepcopy(state)
    group = state.get('ptr', {}).get('node_group')
    mapping = _FEATURE_STATE['socket_maps'].get(group['name'], {}) if group else {}
    properties = state.get('nested', {}).get('properties', {})
    for container in properties.get('nested', {}).values():
        values = container.get('nested', {})
        container['nested'] = {mapping.get(key, key): item for key, item in values.items()}
    panels = properties.get('nested', {}).get('panels')
    if panels:
        panel_keys = {'open_' + old[6:]: 'open_' + new[6:]
                      for old, new in mapping.items() if old.startswith('Panel_')}
        panels['props'] = {panel_keys.get(key, key): value for key, value in panels['props'].items()}
    return state


def _remap_animation(owner, record):
    # Source socket identifiers can have gaps after interface editing. Blender
    # generates new identifiers on rebuild; bind custom values and animated /
    # driven paths to their corresponding interface instead of a stale key.
    import copy
    record = copy.deepcopy(record)
    actions = [record['action']] + [s['action'] for t in record['tracks'] for s in t['strips']]
    for action in actions:
        if action:
            for curve in action['curves']:
                curve['path'] = _remap_modifier_path(owner, curve['path'])
    for driver in record['drivers']:
        driver['path'] = _remap_modifier_path(owner, driver['path'])
    return record


def _set_modifier_custom(modifier, record):
    values = dict(record['custom'])
    for old, new in _modifier_socket_keys(modifier).items():
        for suffix in ('', '_use_attribute', '_attribute_name'):
            if old + suffix in record['custom']:
                values.pop(old + suffix, None)
    for old, new in _modifier_socket_keys(modifier).items():
        for suffix in ('', '_use_attribute', '_attribute_name'):
            if old + suffix in record['custom']:
                values[new + suffix] = record['custom'][old + suffix]
    _set_custom(modifier, values)
    panels = record.get('panels', [])
    if panels:
        if len(panels) != len(modifier.panels):
            raise ValueError('几何节点面板数量无法恢复：' + modifier.name)
        for target, props_ in zip(modifier.panels, panels):
            bad = setp(target, props_)
            if bad:
                raise ValueError('几何节点面板未恢复：' + str(bad))


def feature_finish(data, obs):
    feature = data.get('extensions')
    if not feature:
        return
    _set_custom(bpy.context.scene, feature['scene_custom'])
    for name, item in feature['objects'].items():
        obj = obs[name]
        _set_custom(obj, item['custom'])
        _restore_constraints(obj.constraints, item['constraints'])
        for bone, records in item['pose_constraints'].items():
            _restore_constraints(obj.pose.bones[bone].constraints, records)
        for bone, record in item['pose_state'].items():
            pb = obj.pose.bones[bone]
            bad = setp(pb, record['props'])
            if bad:
                raise ValueError('骨骼姿态未恢复：' + name + '/' + bone + ': ' + str(bad))
            _set_custom(pb, record['custom'])
        for bone, values in item['bone_custom'].items():
            _set_custom(obj.data.bones[bone], values)
        for modifier, record in zip(obj.modifiers, item['modifiers']):
            if modifier.type != record['type'] or modifier.name != record['name']:
                raise ValueError('修改器顺序与保存数据不同：' + name)
            _apply(modifier, _remap_modifier_state(modifier, record['state']), 'objects.' + name + '.' + modifier.name)
            _set_modifier_custom(modifier, record)
    for item in feature['data_states']:
        owner = _resolve(item['owner'])
        _apply(owner, item['state'], owner.name)
        _set_custom(owner, item['custom'])
    for owner, key, ref in _FEATURE_STATE['deferred']:
        setattr(owner, key, _resolve(ref))
    for owner, values in _FEATURE_STATE['custom_deferred']:
        _set_custom(owner, values)
    for interface, state in _FEATURE_STATE['interfaces']:
        _apply(interface, state, 'node_groups.interface')
    for socket, value, label in _FEATURE_STATE['socket_deferred']:
        _set_socket(socket, value, label)
    for item in feature['animations']:
        _restore_animation(_remap_animation(_resolve(item['owner']), item))


def feature_install(namespace):
    _FEATURE_STATE['legacy_setp'] = namespace['setp']
    namespace['setp'] = feature_setp
    _FEATURE_STATE['legacy_load_tree'] = namespace['load_tree']
    namespace['audit'] = feature_audit
    namespace['dump_tree'] = feature_dump_tree
    namespace['load_tree'] = feature_load_tree
    namespace['write_files'] = feature_write_files
    # Old object driver loader only resolves Object IDs. V2 restores drivers
    # after all data blocks exist. The v1 reader remains usable unchanged.
    original = namespace['load_drivers']
    def load_or_defer(owner, drivers):
        if _FEATURE_STATE.get('data', {}).get('version') != 2:
            return original(owner, drivers)
    namespace['load_drivers'] = load_or_defer


def feature_setp(st, values):
    # JSON stores matrix rows; assigning nested Python lists to RNA matrix
    # properties treats them as columns. Preserve the matrix type explicitly.
    # This matters for Child Of inverse offsets and matrix-valued node fields.
    converted = {}
    for key, value in values.items():
        if isinstance(value, list) and isinstance(getattr(st, key, None), mathutils.Matrix):
            value = mathutils.Matrix(value)
        converted[key] = value
    return _FEATURE_STATE['legacy_setp'](st, converted)


def feature_write_files(data, out):
    """Materialize resources only under the destination, independently of cwd."""
    from pathlib import Path, PurePosixPath
    base = Path(out).resolve().parent
    for relative, encoded in data.get('embedded_files', {}).items():
        name = relative[2:] if relative.startswith('//') else relative
        parts = PurePosixPath(name)
        if (not parts.parts or parts.is_absolute() or '..' in parts.parts
                or ':' in name or '\\' in name or '\x00' in name):
            raise ValueError('嵌入资源路径越界：' + relative)
        target = base.joinpath(*parts.parts)
        if not target.resolve().is_relative_to(base):
            raise ValueError('嵌入资源不能写出恢复目录')
        raw = zlib.decompress(base64.b64decode(encoded, validate=True))
        if target.exists():
            if not target.is_file() or target.read_bytes() != raw:
                raise ValueError('嵌入资源不能覆盖现有文件：' + relative)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(raw)
