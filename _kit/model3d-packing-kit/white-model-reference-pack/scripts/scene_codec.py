"""Blend <-> scene.json (5 件套 model_3d/reconstruction, user 2026-11-13: 「刚才云端跑的这些，用这5件套」).
Self-contained (only bpy): copied into the package as reconstruct.py.

    blender -b <scene.blend> -P scene_json.py -- export scene.json
    blender -b --factory-startup -P reconstruct.py -- scene.json rebuilt.blend          # build
    blender -b <any.blend> -P scene_json.py -- probe probe.json [frames]                 # numbers for verification

scene.json holds everything our clay blends use: scene / render / EEVEE / colour-management / Workbench settings,
world (node tree), collections (+ view-layer exclude / hide), materials (node trees), meshes (vertices, polygons,
per-face material, smooth), cameras, lights, empties, object transforms / parents / visibility flags, modifiers
(Mesh Cache keeps its relative file path: //people/<name>_sam.pc2 must sit next to the rebuilt blend), timeline
markers and every F-curve (keys, interpolation, handles, extrapolation) on objects, object data, materials, world.
Simple RNA properties are written generically (bool / int / float / enum / string, arrays), so a setting the clay
pipeline adds later still round-trips.  probe: per sampled frame every object's world matrix, the live camera, lens,
sensor, shift and the evaluated vertices of deformed meshes (Mesh Cache), for comparing an original with a rebuild.
"""
import bpy, sys, os, json, math, zlib, base64, mathutils

SIMPLE = {'BOOLEAN', 'INT', 'FLOAT', 'ENUM', 'STRING'}
SKIP = {'rna_type', 'name', 'name_full', 'session_uid', 'is_evaluated', 'original', 'users', 'use_fake_user',
        'use_extra_user', 'is_embedded_data', 'is_library_indirect', 'library_weak_reference', 'tag', 'is_runtime_data',
        'is_missing', 'use_extra_recalc_object', 'use_extra_recalc_data', 'bl_idname', 'bl_label', 'bl_description',
        'bl_icon', 'bl_static_type', 'bl_width_default', 'bl_width_min', 'bl_width_max', 'bl_height_default',
        'bl_height_min', 'bl_height_max', 'type', 'select', 'show_options', 'show_preview', 'show_texture', 'dimensions',
        'mode', 'filepath_raw', 'is_active_output', 'matrix_world', 'matrix_local', 'matrix_basis',
        'matrix_parent_inverse'}


def props(st, extra_skip=()):
    out = {}
    if st is None:
        return out
    for p in st.bl_rna.properties:
        k = p.identifier
        if k in SKIP or k in extra_skip or p.type not in SIMPLE or p.is_readonly:
            continue
        try:
            v = getattr(st, k)
        except Exception:
            continue
        if p.type == 'ENUM' and v == '':      # 枚举当前没有有效项（存的值不在可选列表里），Blender 读出空串，写不回去
            continue
        if isinstance(v, set):
            v = sorted(v)
        elif hasattr(v, '__len__') and not isinstance(v, str):
            v = list(v)
            v = [list(x) if hasattr(x, '__len__') else x for x in v]
        if isinstance(v, float) and not math.isfinite(v):
            continue
        out[k] = v
    return out


def setp(st, d):
    bad = []
    for _ in range(2):                       # some settings depend on others (an enum unlocking a range)
        bad = []
        for k, v in d.items():
            try:
                setattr(st, k, set(v) if isinstance(v, list) and v and isinstance(v[0], str) and
                        isinstance(getattr(st, k, None), set) else v)
            except Exception:
                bad.append(k)
    return bad


# ---------------------------------------------------------------- animation
def fcurves_of(idb):
    ad = getattr(idb, 'animation_data', None)
    if ad is None or ad.action is None:
        return []
    act = ad.action
    if hasattr(act, 'layers') and getattr(ad, 'action_slot', None) is not None:
        from bpy_extras import anim_utils
        cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
        return list(cb.fcurves) if cb else []
    return list(getattr(act, 'fcurves', []))


def dump_drivers(idb):
    ad = getattr(idb, 'animation_data', None)
    out = []
    for fc in (ad.drivers if ad else []):
        dr = fc.driver
        out.append({'path': fc.data_path, 'index': fc.array_index, 'type': dr.type, 'expr': dr.expression,
                    'vars': [{'name': v.name, 'type': v.type,
                              't': [{'id_type': t.id_type, 'id': t.id.name if t.id else None, 'path': t.data_path,
                                     'bone': t.bone_target, 'tt': t.transform_type, 'ts': t.transform_space}
                                    for t in v.targets]} for v in dr.variables],
                    'mods': [{'type': m.type, 'mode': getattr(m, 'mode', None), 'add': getattr(m, 'use_additive', False),
                              'order': getattr(m, 'poly_order', 1), 'coef': list(getattr(m, 'coefficients', []))}
                             for m in fc.modifiers],                    # rigify 的 IK/FK 开关靠 Generator（1 - x）
                    'keys': [list(k.co) for k in fc.keyframe_points]})
    return out


def load_drivers(idb, drs):
    for d in drs or []:
        fc = idb.driver_add(d['path'], d['index']) if d['index'] >= 0 and _is_array(idb, d['path']) else idb.driver_add(d['path'])
        dr = fc.driver; dr.type = d['type']; dr.expression = d['expr']
        for vd in d['vars']:
            v = dr.variables.new(); v.name = vd['name']; v.type = vd['type']
            for t, td in zip(v.targets, vd['t']):
                if v.type == 'SINGLE_PROP':
                    t.id_type = td['id_type']
                t.id = bpy.data.objects.get(td['id']) if td['id'] else None
                t.data_path = td['path']; t.bone_target = td['bone']
                try:
                    t.transform_type = td['tt']; t.transform_space = td['ts']
                except Exception:
                    pass
        if 'mods' in d:
            for m in list(fc.modifiers):
                fc.modifiers.remove(m)
            for md in d['mods']:
                m = fc.modifiers.new(md['type'])
                if md['type'] == 'GENERATOR':
                    m.mode = md['mode']; m.use_additive = md['add']; m.poly_order = md['order']
                    for i, c in enumerate(md['coef'][:len(m.coefficients)]):
                        m.coefficients[i] = c
            for co in d.get('keys', []):
                fc.keyframe_points.insert(co[0], co[1])


def _is_array(idb, path):
    try:
        v = idb.path_resolve(path)
        return hasattr(v, '__len__') and not isinstance(v, str)
    except Exception:
        return False


def dump_anim(idb):
    out = []
    for fc in fcurves_of(idb):
        n = len(fc.keyframe_points)
        co, hl, hr = [0.0] * 2 * n, [0.0] * 2 * n, [0.0] * 2 * n
        fc.keyframe_points.foreach_get('co', co)
        fc.keyframe_points.foreach_get('handle_left', hl)
        fc.keyframe_points.foreach_get('handle_right', hr)
        kp = fc.keyframe_points
        out.append({'path': fc.data_path, 'index': fc.array_index, 'extrapolation': fc.extrapolation,
                    'mute': fc.mute, 'co': co, 'hl': hl, 'hr': hr,
                    'interp': [k.interpolation for k in kp], 'hlt': [k.handle_left_type for k in kp],
                    'hrt': [k.handle_right_type for k in kp], 'easing': [k.easing for k in kp]})
    return out


def load_anim(idb, curves, name):
    if not curves:
        return
    idb.animation_data_create()
    act = bpy.data.actions.new(name)
    idb.animation_data.action = act
    for c in curves:
        if hasattr(act, 'fcurve_ensure_for_datablock'):
            fc = act.fcurve_ensure_for_datablock(idb, c['path'], index=c['index'])
        else:
            fc = act.fcurves.new(c['path'], index=c['index'])
        n = len(c['co']) // 2
        fc.keyframe_points.add(n)
        fc.keyframe_points.foreach_set('co', c['co'])
        for i, k in enumerate(fc.keyframe_points):
            k.interpolation = c['interp'][i]; k.easing = c['easing'][i]
            k.handle_left_type = c['hlt'][i]; k.handle_right_type = c['hrt'][i]
        fc.keyframe_points.foreach_set('handle_left', c['hl'])
        fc.keyframe_points.foreach_set('handle_right', c['hr'])
        fc.extrapolation = c['extrapolation']; fc.mute = c['mute']
        fc.update()
        fc.keyframe_points.foreach_set('handle_left', c['hl'])     # update() recomputes AUTO handles: restore exact
        fc.keyframe_points.foreach_set('handle_right', c['hr'])


# ---------------------------------------------------------------- node trees
def sock_val(s):
    if not hasattr(s, 'default_value'):
        return None
    v = s.default_value
    return list(v) if hasattr(v, '__len__') and not isinstance(v, str) else v


def dump_tree(nt):
    if nt is None:
        return None
    nodes = []
    for n in nt.nodes:
        nodes.append({'id': n.bl_idname, 'name': n.name, 'label': n.label, 'loc': list(n.location),
                      'props': props(n, ('location', 'width', 'height', 'hide', 'mute', 'label', 'color',
                                         'use_custom_color', 'parent')),
                      'mute': n.mute,
                      'in': [[i, s.identifier, sock_val(s)] for i, s in enumerate(n.inputs) if sock_val(s) is not None],
                      'out': [[i, s.identifier, sock_val(s)] for i, s in enumerate(n.outputs) if sock_val(s) is not None]})
        cr = getattr(n, 'color_ramp', None)                        # ColorRamp stops (nested struct)
        if cr is not None:
            nodes[-1]['ramp'] = {'interpolation': cr.interpolation, 'color_mode': cr.color_mode,
                                 'hue_interpolation': cr.hue_interpolation,
                                 'el': [[e.position, list(e.color)] for e in cr.elements]}
        mp = getattr(n, 'mapping', None)                           # RGB / vector / float curves
        if mp is not None and hasattr(mp, 'curves'):
            nodes[-1]['curves'] = {'use_clip': mp.use_clip, 'c': [[[list(p.location), p.handle_type] for p in c.points]
                                                               for c in mp.curves]}
    links = [[l.from_node.name, list(l.from_node.outputs).index(l.from_socket), l.to_node.name,
              list(l.to_node.inputs).index(l.to_socket)] for l in nt.links]
    return {'nodes': nodes, 'links': links}


def load_tree(nt, d):
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    by = {}
    for nd in d['nodes']:
        n = nt.nodes.new(nd['id'])
        n.name, n.label, n.location, n.mute = nd['name'], nd['label'], nd['loc'], nd['mute']
        setp(n, nd['props'])
        by[nd['name']] = n
        if 'ramp' in nd:
            r, cr = nd['ramp'], n.color_ramp
            cr.interpolation, cr.color_mode, cr.hue_interpolation = r['interpolation'], r['color_mode'], r['hue_interpolation']
            while len(cr.elements) > 1:
                cr.elements.remove(cr.elements[-1])
            cr.elements[0].position, cr.elements[0].color = r['el'][0]
            for pos, col in r['el'][1:]:
                cr.elements.new(pos).color = col
        if 'curves' in nd:
            mp = n.mapping; mp.use_clip = nd['curves']['use_clip']
            for c, pts in zip(mp.curves, nd['curves']['c']):
                while len(c.points) > 2:
                    c.points.remove(c.points[-1])
                for k, (loc, ht) in enumerate(pts):
                    pt = c.points[k] if k < 2 else c.points.new(*loc)
                    pt.location, pt.handle_type = loc, ht
            mp.update()
        for i, _ident, v in nd['in']:
            try:
                n.inputs[i].default_value = v
            except Exception:
                pass
        for i, _ident, v in nd['out']:
            try:
                n.outputs[i].default_value = v
            except Exception:
                pass
    for a, ai, b, bi in d['links']:
        nt.links.new(by[a].outputs[ai], by[b].inputs[bi])


# ---------------------------------------------------------------- audit (SCENE_JSON_SPEC.md §5)
OK_OBJ = {'MESH', 'CAMERA', 'LIGHT', 'EMPTY', 'ARMATURE'}
OK_MOD = {'SUBSURF', 'ARMATURE', 'MESH_CACHE', 'BEVEL', 'SOLIDIFY', 'TRIANGULATE', 'EDGE_SPLIT', 'WELD', 'DECIMATE',
          'WIREFRAME', 'BOOLEAN', 'MIRROR', 'ARRAY', 'SMOOTH', 'DISPLACE'}
NOT_APPLIED_OK = ('use_mesh_mirror_x', 'use_mesh_mirror_y', 'use_mesh_mirror_z')   # §6：编辑模式镜像开关，Blender 不给这类物体存


def obj_ptrs(st, skip=()):
    """Object-typed pointers (constraint space_object, modifier mirror_object …) by name; written as 'ptr'."""
    out = {}
    for p in st.bl_rna.properties:
        if p.type == 'POINTER' and not p.is_readonly and p.identifier not in skip:
            try:
                v = getattr(st, p.identifier)
            except Exception:
                continue
            if isinstance(v, bpy.types.Object):
                out[p.identifier] = v.name
    return out


def set_ptrs(st, d, obs):
    bad = []
    for k, v in (d or {}).items():
        try:
            setattr(st, k, obs.get(v))
        except Exception:
            bad.append(k)
    return bad


def _ptrs(st, skip=()):
    """POINTER properties that are set but not written by props() (would be silently lost)."""
    out = []
    for p in st.bl_rna.properties:
        if p.type == 'POINTER' and not p.is_readonly and p.identifier not in skip:
            try:
                v = getattr(st, p.identifier)
            except Exception:
                continue
            if isinstance(v, bpy.types.ID) and not isinstance(v, bpy.types.Object):   # Object 指针写进 'ptr'
                out.append(p.identifier)
    return out


def audit():
    """Everything in the scene the json would not carry. Empty list = the json can rebuild it (spec §5)."""
    sc = bpy.context.scene; bad = []
    for lib in bpy.data.libraries:
        bad.append(f'链接库 {lib.filepath}')
    for o in sc.objects:
        n = o.name
        if o.type not in OK_OBJ:
            bad.append(f'{n}: 物体类型 {o.type}')
        if o.constraints:
            bad.append(f'{n}: 物体约束 {[c.type for c in o.constraints]}')
        if o.type == 'EMPTY' and o.instance_type != 'NONE':
            bad.append(f'{n}: 实例 {o.instance_type}')
        ad = o.animation_data
        if ad and any(t.strips for t in ad.nla_tracks):
            bad.append(f'{n}: NLA 轨道 {[t.name for t in ad.nla_tracks]}')
        if ad:
            for fc in ad.drivers:
                if fc.driver.type == 'SCRIPTED' and not fc.driver.is_simple_expression:
                    bad.append(f'{n}: 要 Python 的驱动 {fc.data_path} = {fc.driver.expression}')
        if o.type == 'MESH':
            me = o.data
            if me.shape_keys:
                bad.append(f'{n}: 形态键')
            if me.uv_layers and any(nd.bl_idname in ('ShaderNodeTexImage', 'ShaderNodeUVMap') or
                                    (nd.bl_idname == 'ShaderNodeTexCoord' and nd.outputs['UV'].is_linked)
                                    for s in o.material_slots if s.material and s.material.use_nodes
                                    for nd in s.material.node_tree.nodes):
                bad.append(f'{n}: 材质用到 UV / 贴图')
        for m in o.modifiers:
            if m.type not in OK_MOD:
                bad.append(f'{n}: 修改器 {m.type}')
            elif _ptrs(m, ('object',)):
                bad.append(f'{n}: 修改器 {m.name} 引用 {_ptrs(m, ("object",))}')
            if m.type == 'MESH_CACHE' and not os.path.isfile(bpy.path.abspath(m.filepath)):
                bad.append(f'{n}: Mesh Cache 文件不存在 {m.filepath}')
        if o.type == 'ARMATURE':
            for pb in o.pose.bones:
                for c in pb.constraints:
                    extra = _ptrs(c, ('target', 'pole_target'))
                    if extra:
                        bad.append(f'{n}/{pb.name}: 约束 {c.name} 引用 {extra}')
    trees = [(m.name, m.node_tree) for m in bpy.data.materials if m.users and m.use_nodes]
    trees += [(l.name, l.node_tree) for l in bpy.data.lights if l.users and l.use_nodes]
    if sc.world and sc.world.use_nodes:
        trees.append((sc.world.name, sc.world.node_tree))
    for nm, nt in trees:
        for nd in nt.nodes:
            if _ptrs(nd, ('parent',)):
                bad.append(f'材质 {nm}/{nd.name}: 节点引用 {_ptrs(nd, ("parent",))}（贴图、节点组）')
    if sc.sequence_editor and len(getattr(sc.sequence_editor, 'strips_all', getattr(sc.sequence_editor, 'sequences_all', []))):
        bad.append('视频编辑序列')
    cg = getattr(sc, 'compositing_node_group', None) or getattr(sc, 'node_tree', None)
    if cg is not None and sc.render.use_compositing and len(cg.nodes) > 2:
        bad.append('合成节点')
    return bad


# ---------------------------------------------------------------- export
def export(path):
    sc = bpy.context.scene
    vl = bpy.context.view_layer

    def coll_tree(c, lc):
        return {'name': c.name, 'props': props(c), 'exclude': lc.exclude if lc else False,
                'lc_hide': lc.hide_viewport if lc else False,
                'objects': [o.name for o in c.objects],
                'children': [coll_tree(ch, next((x for x in lc.children if x.collection == ch), None) if lc else None)
                             for ch in c.children]}

    meshes = {}
    for o in sc.objects:
        if o.type == 'MESH' and o.data.name not in meshes:
            me = o.data
            v = [0.0] * 3 * len(me.vertices); me.vertices.foreach_get('co', v)
            lt = [0] * len(me.polygons); me.polygons.foreach_get('loop_total', lt)
            pv = [0] * len(me.loops); me.loops.foreach_get('vertex_index', pv)
            mi = [0] * len(me.polygons); me.polygons.foreach_get('material_index', mi)
            sm = [False] * len(me.polygons); me.polygons.foreach_get('use_smooth', sm)
            ed = [0] * 2 * len(me.edges); me.edges.foreach_get('vertices', ed)
            sa = me.attributes.get('sharp_edge')                       # 硬边（11-19 goldengun 车身）：按顶点对存，重建后边序会变
            sh = [x for i in range(len(me.edges)) if sa and sa.data[i].value for x in ed[2 * i:2 * i + 2]]
            meshes[me.name] = {'v': [round(x, 6) for x in v], 'lt': lt, 'pv': pv, 'mi': mi, 'smooth': sm,
                               'edges': ed if not me.polygons else [], 'sharp': sh,
                               'mats': [m.name if m else None for m in me.materials],
                               'anim': dump_anim(me)}
    mats = {m.name: {'props': props(m), 'use_nodes': m.use_nodes, 'tree': dump_tree(m.node_tree) if m.use_nodes else None,
                     'anim': dump_anim(m)} for m in bpy.data.materials if m.users}
    cams = {c.name: {'props': props(c), 'dof': props(c.dof), 'anim': dump_anim(c)} for c in bpy.data.cameras if c.users}
    lights = {l.name: {'type': l.type, 'props': props(l), 'tree': dump_tree(l.node_tree) if l.use_nodes else None,
                       'anim': dump_anim(l)} for l in bpy.data.lights if l.users}
    # bone custom shapes live outside the scene (fake user): export them too, flagged unlinked
    shapes = {pb.custom_shape for o in sc.objects if o.type == 'ARMATURE' for pb in o.pose.bones if pb.custom_shape}
    extra = [o for o in shapes if o.name not in sc.objects]
    for o in extra:
        if o.type == 'MESH' and o.data.name not in meshes:
            me = o.data
            v = [0.0] * 3 * len(me.vertices); me.vertices.foreach_get('co', v)
            ed = [0] * 2 * len(me.edges); me.edges.foreach_get('vertices', ed)
            meshes[me.name] = {'v': v, 'lt': [], 'pv': [], 'mi': [], 'smooth': [], 'edges': ed, 'mats': [], 'anim': []}
    arms = {}
    for o in sc.objects:
        if o.type == 'ARMATURE' and o.data.name not in arms:
            ad = o.data
            arms[ad.name] = {'props': props(ad, ('pose_position',)), 'pose_position': ad.pose_position,
                             'colls': [[c.name, c.is_visible, [b.name for b in c.bones]] for c in ad.collections_all],
                             'bones': [{'name': b.name, 'm': [list(r) for r in b.matrix_local], 'len': b.length,
                                        'parent': b.parent.name if b.parent else None, 'connect': b.use_connect,   # Bone.use_connect 只读，props() 不带
                                        'props': props(b, ('head', 'tail', 'head_local', 'tail_local', 'length',
                                                           'head_radius', 'tail_radius', 'envelope_distance')),
                                        'pal': b.color.palette} for b in ad.bones],
                             'anim': dump_anim(ad)}
    objs = []
    for o in list(sc.objects) + extra:
        d = {'name': o.name, 'type': o.type, 'data': o.data.name if o.data else None,
             'parent': o.parent.name if o.parent else None, 'parent_type': o.parent_type,
             'parent_bone': o.parent_bone, 'unlinked': o.name not in sc.objects,
             'mpi': [list(r) for r in o.matrix_parent_inverse], 'basis': [list(r) for r in o.matrix_basis],
             'props': props(o, ('parent_type', 'parent_bone', 'track_axis', 'up_axis') ),
             'slots': [[s.link, s.material.name if s.material else None] for s in o.material_slots],
             'mods': [{'type': m.type, 'name': m.name, 'props': props(m),
                       'object': m.object.name if getattr(m, 'object', None) else None,
                       'ptr': obj_ptrs(m, ('object',))} for m in o.modifiers],
             'anim': dump_anim(o), 'drivers': dump_drivers(o)}
        if o.type == 'MESH' and o.vertex_groups:
            gi = {g.index: g.name for g in o.vertex_groups}; W = {g.name: [[], []] for g in o.vertex_groups}
            for v in o.data.vertices:
                for g in v.groups:
                    W[gi[g.group]][0].append(v.index); W[gi[g.group]][1].append(round(g.weight, 6))
            d['vgroups'] = [[nm, *W[nm]] for nm in [g.name for g in o.vertex_groups]]
        if o.type == 'ARMATURE':
            d['pose'] = [{'name': pb.name, 'props': props(pb, ('location', 'rotation_quaternion', 'rotation_euler',
                                                                   'rotation_axis_angle', 'scale', 'head', 'tail', 'matrix')),
                          'shape': pb.custom_shape.name if pb.custom_shape else None, 'pal': pb.color.palette,
                          'custom': {k: pb[k] for k in pb.keys() if isinstance(pb[k], (bool, int, float))},
                          'ui': {k: pb.id_properties_ui(k).as_dict() for k in pb.keys() if isinstance(pb[k], (int, float))},
                          'cons': [{'type': c.type, 'name': c.name, 'props': props(c),
                                    'target': c.target.name if getattr(c, 'target', None) else None,
                                    'pole_target': c.pole_target.name if getattr(c, 'pole_target', None) else None,
                                    # Armature 约束的 targets（rigify SWITCH_PARENT；bullet_fight 11-14 有驱动器指向 targets[0].weight）
                                    'targets': [[t.target.name if t.target else None, t.subtarget, t.weight]
                                                for t in getattr(c, 'targets', [])] if c.type == 'ARMATURE' else [],
                                    'ptr': obj_ptrs(c, ('target', 'pole_target'))}
                                   for c in pb.constraints]} for pb in o.pose.bones]
        objs.append(d)
    w = sc.world
    D = {'format': 'clay-scene-json', 'version': 1, 'blender': bpy.app.version_string,
         'scene': {'name': sc.name, 'props': props(sc), 'render': props(sc.render), 'eevee': props(sc.eevee),
                   'view': props(sc.view_settings), 'display_settings': props(sc.display_settings),
                   'display': props(sc.display), 'shading': props(sc.display.shading),
                   'camera': sc.camera.name if sc.camera else None,
                   'markers': [[m.name, m.frame, m.camera.name if m.camera else None] for m in sc.timeline_markers],
                   'anim': dump_anim(sc)},
         'world': {'name': w.name, 'props': props(w), 'tree': dump_tree(w.node_tree) if w.use_nodes else None,
                   'anim': dump_anim(w)} if w else None,
         'collections': coll_tree(sc.collection, vl.layer_collection),
         'materials': mats, 'meshes': meshes, 'cameras': cams, 'lights': lights, 'armatures': arms, 'objects': objs,
         'custom': {k: (v if isinstance(v, (str, int, float)) else str(v)) for k, v in sc.items()},
         # 文本块（Rigify 的 rig_ui.py 面板脚本，手修版要用）
         'texts': {t.name: {'body': t.as_string(), 'use_module': t.use_module} for t in bpy.data.texts},
         # Mesh Cache 的 pc2 整个嵌进来（zlib + base64），重建时写回新 blend 旁边的同一相对路径，json 之外不要别的文件
         'embedded_files': {m.filepath: base64.b64encode(zlib.compress(open(bpy.path.abspath(m.filepath), 'rb').read(), 6)).decode()
                   for o in sc.objects for m in o.modifiers if m.type == 'MESH_CACHE'}}
    bad = audit()
    if bad:                                    # SCENE_JSON_SPEC §1.3：json 带不走的东西不许静默丢
        sys.exit('EXPORT REFUSED: json 带不走这些（SCENE_JSON_SPEC.md §5）\n  ' + '\n  '.join(bad))
    json.dump(D, open(path, 'w'), ensure_ascii=False, separators=(',', ':'))
    print(f'EXPORT {path}: {len(objs)} objects, {len(meshes)} meshes, {len(mats)} materials, '
          f'{sum(len(o["anim"]) for o in objs)} object F-curves')


# ---------------------------------------------------------------- build
def write_files(D, out):
    base = os.path.dirname(os.path.abspath(out))
    for rel, b in D.get('embedded_files', {}).items():
        fp = os.path.join(base, rel[2:] if rel.startswith('//') else rel)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        open(fp, 'wb').write(zlib.decompress(base64.b64decode(b)))


def build(path, out):
    D = json.load(open(path))
    if D.get('format') != 'clay-scene-json':
        sys.exit(f'{path}: 不是 clay-scene-json（SCENE_JSON_SPEC.md）')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    write_files(D, out)
    sc = bpy.context.scene
    sc.name = D['scene']['name']
    bad = []
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m)
    for name, d in D['materials'].items():
        m = bpy.data.materials.new(name)
        bad += setp(m, d['props'])
        if d['use_nodes']:
            m.use_nodes = True
            load_tree(m.node_tree, d['tree'])
        load_anim(m, d['anim'], name + '_anim')
    for name, d in D['meshes'].items():
        me = bpy.data.meshes.new(name)
        nv = len(d['v']) // 3
        me.vertices.add(nv); me.vertices.foreach_set('co', d['v'])
        if d['lt']:
            ls = [0] * len(d['lt']); s = 0
            for i, t in enumerate(d['lt']):
                ls[i] = s; s += t
            me.loops.add(len(d['pv'])); me.loops.foreach_set('vertex_index', d['pv'])
            me.polygons.add(len(d['lt']))
            me.polygons.foreach_set('loop_start', ls); me.polygons.foreach_set('loop_total', d['lt'])
            me.polygons.foreach_set('material_index', d['mi']); me.polygons.foreach_set('use_smooth', d['smooth'])
        elif d['edges']:
            me.edges.add(len(d['edges']) // 2); me.edges.foreach_set('vertices', d['edges'])
        me.update(calc_edges=True)
        if d.get('sharp'):
            ek = {tuple(sorted(e.vertices)): e.index for e in me.edges}
            sa = me.attributes.get('sharp_edge') or me.attributes.new('sharp_edge', 'BOOLEAN', 'EDGE')
            for i in range(0, len(d['sharp']), 2):
                j = ek.get(tuple(sorted(d['sharp'][i:i + 2])))
                if j is not None: sa.data[j].value = True
        for mn in d['mats']:
            me.materials.append(bpy.data.materials.get(mn) if mn else None)
        load_anim(me, d['anim'], name + '_anim')
    for name, d in D['cameras'].items():
        c = bpy.data.cameras.new(name)
        bad += setp(c, d['props']); bad += setp(c.dof, d['dof'])
        load_anim(c, d['anim'], name + '_anim')
    for name, d in D['lights'].items():
        l = bpy.data.lights.new(name, d['type'])
        bad += setp(l, d['props'])
        if d['tree']:
            l.use_nodes = True; load_tree(l.node_tree, d['tree'])
        load_anim(l, d['anim'], name + '_anim')
    for name, d in D.get('armatures', {}).items():
        bpy.data.armatures.new(name)
    data = {'MESH': bpy.data.meshes, 'CAMERA': bpy.data.cameras, 'LIGHT': bpy.data.lights, 'ARMATURE': bpy.data.armatures}
    obs = {}
    for d in D['objects']:
        ob = bpy.data.objects.new(d['name'], data[d['type']][d['data']] if d['type'] in data else None)
        obs[d['name']] = ob
        if d.get('unlinked'):
            ob.use_fake_user = True

    def coll(c, parent):                       # recreate the collection tree, link objects
        if parent is None:
            col = sc.collection
        else:
            col = bpy.data.collections.new(c['name']); parent.children.link(col)
            setp(col, c['props'])
        for on in c['objects']:
            col.objects.link(obs[on])
        for ch in c['children']:
            coll(ch, col)

    def lc_flags(c, lc):
        for ch in c['children']:
            x = next(y for y in lc.children if y.collection.name == ch['name'])
            x.exclude = ch['exclude']; x.hide_viewport = ch['lc_hide']
            if not ch['exclude']:
                lc_flags(ch, x)
    coll(D['collections'], None)
    lc_flags(D['collections'], bpy.context.view_layer.layer_collection)
    for d in D['objects']:                     # armatures: bones in edit mode, before anything parents to a bone
        if d['type'] != 'ARMATURE':
            continue
        ob = obs[d['name']]; A = D['armatures'][d['data']]; ad = ob.data
        if not ad.bones:
            bpy.context.view_layer.objects.active = ob
            for o in bpy.context.view_layer.objects:
                o.select_set(False)
            ob.select_set(True)
            bpy.ops.object.mode_set(mode='EDIT')
            for b in A['bones']:
                eb = ad.edit_bones.new(b['name']); eb.head = (0, 0, 0); eb.tail = (0, b['len'], 0)
                eb.matrix = mathutils.Matrix(b['m']); eb.length = b['len']
            for b in A['bones']:
                eb = ad.edit_bones[b['name']]
                if b['parent']:
                    eb.parent = ad.edit_bones[b['parent']]
                    eb.use_connect = b.get('connect', False)
                setp(eb, {k: v for k, v in b['props'].items() if k in ('use_connect', 'use_deform', 'inherit_scale',
                                                                        'use_inherit_rotation', 'use_local_location',
                                                                        'use_relative_parent', 'roll')})
            bpy.ops.object.mode_set(mode='OBJECT')
            bad += setp(ad, A['props']); ad.pose_position = A['pose_position']
            for c in list(ad.collections_all):
                ad.collections.remove(c)
            for cn_, vis, bn in A['colls']:
                bc = ad.collections.new(cn_); bc.is_visible = vis
                for x in bn:
                    bc.assign(ad.bones[x])
            for b in A['bones']:
                bad += [f"{b['name']}.{k}" for k in setp(ad.bones[b['name']], b['props'])]
                ad.bones[b['name']].color.palette = b['pal']
            load_anim(ad, A['anim'], d['data'] + '_anim')
        for pd in d['pose']:
            pb = ob.pose.bones[pd['name']]
            bad += [f"{pd['name']}.{k}" for k in setp(pb, {k: v for k, v in pd['props'].items() if k != 'matrix'})]
            pb.custom_shape = obs.get(pd['shape']) if pd['shape'] else None
            pb.color.palette = pd['pal']
            for k, v in pd['custom'].items():
                pb[k] = v
                ui = pd['ui'].get(k, {})
                pb.id_properties_ui(k).update(**{x: ui[x] for x in ('min', 'max', 'description') if x in ui})
            for cd in pd['cons']:
                c = pb.constraints.new(cd['type']); c.name = cd['name']
                if cd['target']:
                    c.target = obs[cd['target']]
                if cd['pole_target']:
                    c.pole_target = obs[cd['pole_target']]
                for tn, sub, wt in cd.get('targets', []):
                    t = c.targets.new(); t.target = obs.get(tn) if tn else None; t.subtarget = sub; t.weight = wt
                bad += [f"{pd['name']}.{cd['name']}.{k}" for k in set_ptrs(c, cd.get('ptr'), obs)]
                bad += [f"{pd['name']}.{cd['name']}.{k}" for k in setp(c, cd['props'])]
    for d in D['objects']:
        ob = obs[d['name']]
        if d['parent']:
            ob.parent = obs[d['parent']]; ob.parent_type = d['parent_type']
            if d['parent_type'] == 'BONE':
                ob.parent_bone = d['parent_bone']
        bad += [f"{d['name']}.{k}" for k in setp(ob, d['props'])]
        ob.matrix_parent_inverse = mathutils.Matrix(d['mpi'])          # Matrix(rows); a plain list is read column-major
        for i, (link, mn) in enumerate(d['slots']):
            if i < len(ob.material_slots):
                ob.material_slots[i].link = link
                ob.material_slots[i].material = bpy.data.materials.get(mn) if mn else None
        for nm, vi, w in d.get('vgroups', []):
            g = ob.vertex_groups.new(name=nm)
            for i_, w_ in zip(vi, w):
                g.add([i_], w_, 'REPLACE')
        for md in d['mods']:
            m = ob.modifiers.new(md['name'], md['type'])
            if md.get('object'):
                m.object = obs[md['object']]
            bad += [f"{d['name']}.{md['name']}.{k}" for k in set_ptrs(m, md.get('ptr'), obs)]
            bad += [f"{d['name']}.{md['name']}.{k}" for k in setp(m, md['props'])]
        if 'basis' in d and not d['anim']:
            ob.matrix_basis = mathutils.Matrix(d['basis'])
        load_anim(ob, d['anim'], d['name'] + '_anim')
        load_drivers(ob, d.get('drivers'))
    S = D['scene']
    bad += setp(sc, S['props']); bad += setp(sc.render, S['render']); bad += setp(sc.eevee, S['eevee'])
    bad += setp(sc.display_settings, S['display_settings']); bad += setp(sc.view_settings, S['view'])
    bad += setp(sc.display, S['display']); bad += setp(sc.display.shading, S['shading'])
    sc.camera = obs.get(S['camera'])
    for n, f, cam in S['markers']:
        mk_ = sc.timeline_markers.new(n, frame=f)
        mk_.camera = obs.get(cam) if cam else None
    load_anim(sc, S['anim'], 'scene_anim')
    if D['world']:
        w = bpy.data.worlds.new(D['world']['name']); sc.world = w
        bad += setp(w, D['world']['props'])
        if D['world']['tree']:
            w.use_nodes = True; load_tree(w.node_tree, D['world']['tree'])
        load_anim(w, D['world']['anim'], 'world_anim')
    for k, v in D.get('custom', {}).items():
        sc[k] = v
    for nm, t in D.get('texts', {}).items():
        tx = bpy.data.texts.new(nm); tx.from_string(t['body']); tx.use_module = t['use_module']
    sc.frame_set(sc.frame_start)
    bpy.ops.wm.save_as_mainfile(filepath=out, relative_remap=False)
    print(f'BUILD {out}: {len(obs)} objects; settings not applied: {len(bad)}' + (f' ({", ".join(bad[:12])})' if bad else ''))
    odd = [b for b in bad if not b.endswith(NOT_APPLIED_OK)]          # SCENE_JSON_SPEC §6 白名单之外的都算失败
    if odd:
        sys.exit(f'BUILD FAIL: {len(odd)} 项不在白名单里没设上: {", ".join(odd[:20])}')


# ---------------------------------------------------------------- probe
def probe(path, frames=None):
    sc = bpy.context.scene
    f0, f1 = sc.frame_start, sc.frame_end
    fr = [int(x) for x in frames.split(',')] if frames else sorted({f0, f1, *range(f0, f1 + 1, max(1, (f1 - f0) // 12))})
    out = {'frames': fr, 'res': [sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage],
           'fps': [sc.render.fps, sc.render.fps_base], 'range': [f0, f1], 'per': {}}
    dg = bpy.context.evaluated_depsgraph_get()
    deform = [o for o in sc.objects if o.type == 'MESH' and any(m.type in ('MESH_CACHE', 'ARMATURE') for m in o.modifiers)]
    # 第一遍照原样：当前相机、可见性、变形顶点
    for f in fr:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        P = {'cam': sc.camera.name if sc.camera else None, 'obj': {}, 'vis': {}, 'deform': {}}
        for o in sc.objects:
            P['vis'][o.name] = [o.hide_render, o.hide_viewport]
        for o in deform:
            if o.hide_render or o.hide_viewport:      # 这一帧看不见：视口隐藏的物体不求值，顶点是旧的，不比（11-19 c1118m 老终版）
                P['deform'][o.name] = []; continue
            e = o.evaluated_get(dg).data
            n = len(e.vertices)
            P['deform'][o.name] = [round(c, 5) for i in range(0, n, max(1, n // 200)) for c in e.vertices[i].co]
        out['per'][str(f)] = P
    # 第二遍取世界矩阵：视口隐藏的物体（物体 / 集合 / 视图层集合）Blender 后台不求值，matrix_world 停在存盘时的旧值，
    # 主工程和重建出来的旧值不一样，比了就是假的「对不上」（11-24 客户质检 11 段 rebuild_mismatch，差的全是这一帧隐藏的物体，
    # 看得见的最大差 1e-6）。临时解除视口隐藏、静音 hide_viewport 曲线，按动画求出真位置再比；只在内存里改，不存盘。
    for o in sc.objects:
        for fc in fcurves_of(o):
            if fc.data_path == 'hide_viewport':
                fc.mute = True
        o.hide_viewport = False
    for c in bpy.data.collections:
        c.hide_viewport = False
    def _lc(lc):
        lc.exclude = False
        for ch in lc.children:
            _lc(ch)
        lc.hide_viewport = False
    for ch in bpy.context.view_layer.layer_collection.children:
        _lc(ch)
    for f in fr:
        sc.frame_set(f)
        bpy.context.evaluated_depsgraph_get()
        P = out['per'][str(f)]
        for o in sc.objects:
            P['obj'][o.name] = [round(x, 6) for r in o.matrix_world for x in r]
            if o.type == 'CAMERA':
                c = o.data
                P['obj'][o.name] += [c.lens, c.sensor_width, c.shift_x, c.shift_y]
    json.dump(out, open(path, 'w'))
    print(f'PROBE {path}: {len(fr)} frames, {len(sc.objects)} objects, {len(deform)} deformed')


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if a and a[0] == 'export':
        export(a[1])
    elif a and a[0] == 'audit':
        b = audit()
        print(f'AUDIT {len(b)}' + ''.join(f'\n  {x}' for x in b))
    elif a and a[0] == 'probe':
        probe(a[1], a[2] if len(a) > 2 else None)
    elif a and a[0] == 'build':
        build(a[1], a[2])
    elif len(a) == 2:                           # reconstruct.py -- scene.json out.blend
        build(a[0], a[1])
    else:
        sys.exit(__doc__)
