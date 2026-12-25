"""Blender-independent validation of the versioned scene feature graph."""
import math
import base64
import binascii


def validate_extensions(data, need):
    feature = data.get('extensions')
    need(isinstance(feature, dict), '新版 JSON 缺少扩展数据')
    need(feature.get('schema') == 'bingzi.scene-features/1', '扩展版本不匹配')
    for key in ('curves', 'shape_keys', 'meshes', 'objects', 'node_groups', 'images'):
        need(isinstance(feature.get(key), dict), '扩展表缺失：' + key)
    need(isinstance(feature.get('animations'), list), '缺少扩展动画表')
    need(isinstance(feature.get('data_states'), list), '缺少数据属性表')
    need(isinstance(feature.get('capabilities'), list), '缺少恢复能力声明')
    need(isinstance(feature.get('scene_custom'), dict), '缺少场景自定义属性')
    need(isinstance(feature.get('fonts', {}), dict), '字体表类型错误')
    objects = {o['name']: o for o in data['objects']}
    groups = feature['node_groups']
    worlds = {data['world']['name']} if data.get('world') else set()
    collections = set()
    def coll(tree):
        collections.add(tree['name'])
        for child in tree['children']:
            coll(child)
    coll(data['collections'])
    tables = {'objects': objects, 'meshes': data['meshes'], 'curves': feature['curves'],
              'shape_keys': feature['shape_keys'], 'materials': data['materials'],
              'armatures': data['armatures'], 'cameras': data['cameras'], 'lights': data['lights'],
              'node_groups': groups, 'images': feature['images'], 'fonts': feature.get('fonts', {}), 'worlds': worlds,
              'collections': collections, 'scenes': {data['scene']['name']}, 'texts': data['texts']}
    for name, text in data['texts'].items():
        need(isinstance(text, dict) and isinstance(text.get('body'), str)
             and type(text.get('use_module')) is bool, '脚本文本数据不完整：' + name)
    def reference(ref):
        need(isinstance(ref, dict) and isinstance(ref.get('table'), str), '引用格式不正确')
        if ref['table'] == 'node_trees':
            need(ref.get('owner', {}).get('table') in ('materials', 'worlds', 'lights'), '节点树所属数据类型无效')
            reference(ref['owner'])
        else:
            need(ref['table'] in tables and ref.get('name') in tables[ref['table']], '引用缺失：' + str(ref))
    def walk(value):
        if isinstance(value, dict):
            if set(value) == {'$ref'}:
                reference(value['$ref'])
            else:
                for item in value.values():
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, float):
            need(math.isfinite(value), '扩展数据含无效数值')
    walk(feature)
    def mapping(value, label):
        need(isinstance(value, dict), label + ' 应为对象')
    def state(value, label):
        mapping(value, label)
        for key in ('props', 'ptr', 'nested'):
            mapping(value.get(key), label + '.' + key)
        for ref in value['ptr'].values():
            reference(ref)
        for key, child in value['nested'].items():
            state(child, label + '.' + key)
    def constraint(value, label):
        need(isinstance(value.get('name'), str) and isinstance(value.get('type'), str), label + ' 名称或类型缺失')
        state(value.get('state'), label)
        for target in value.get('targets', []):
            state(target, label + '.target')
    def fcurves(values, label):
        need(isinstance(values, list), label + ' 缺少动画曲线')
        for fc in values:
            need(isinstance(fc.get('path'), str) and type(fc.get('index')) is int, label + ' 动画通道不完整')
            mapping(fc.get('settings'), label + '.settings')
            need(isinstance(fc.get('keys'), list) and isinstance(fc.get('samples'), list), label + ' 缺少动画点')
            for point in fc['keys']:
                need(isinstance(point.get('co'), list) and len(point['co']) == 2, label + ' 关键帧坐标不完整')
            need(not fc['samples'], label + ' 采样动画尚不支持')
            need(isinstance(fc.get('modifiers'), list), label + ' 缺少动画修改器表')
            for mod in fc['modifiers']:
                need(isinstance(mod.get('type'), str), label + ' 动画修改器缺少类型')
                state(mod.get('state'), label + '.modifier')
    def action(value, label):
        if value is None:
            return
        need(isinstance(value.get('name'), str) and 'slot' in value, label + ' 动作标识缺失')
        fcurves(value.get('curves'), label)
    def tree(value, label):
        mapping(value, label)
        need(isinstance(value.get('nodes'), list) and isinstance(value.get('links'), list), label + ' 节点或连线缺失')
        names = [n.get('name') for n in value['nodes']]
        need(all(isinstance(n, str) for n in names) and len(names) == len(set(names)), label + ' 节点名称重复或缺失')
        for node in value['nodes']:
            need(isinstance(node.get('id'), str) and isinstance(node.get('label'), str), label + ' 节点类型缺失')
            need(isinstance(node.get('loc'), list) and len(node['loc']) == 2 and type(node.get('mute')) is bool, label + ' 节点位置或开关缺失')
            state(node.get('state'), label + '.' + node['name'])
            if 'custom' in node:
                mapping(node['custom'], label + '.node.custom')
            if node.get('paired_output') is not None:
                need(node['paired_output'] in names, label + ' 节点配对对象不存在')
            mapping(node.get('items', {}), label + '.node.items')
            for key, items in node.get('items', {}).items():
                need(key in ('capture_items', 'repeat_items', 'enum_items', 'index_switch_items',
                             'input_items', 'main_items', 'generation_items')
                     and isinstance(items, list), label + ' 节点集合类型无效')
                for item in items:
                    need(item.get('name') is None or isinstance(item['name'], str), label + ' 节点集合名称无效')
                    need(isinstance(item.get('create'), list) and all(isinstance(v, str) for v in item['create']), label + ' 节点集合创建参数缺失')
                    state(item.get('state'), label + '.node.item')
            need(node.get('parent') is None or node['parent'] in names, label + ' 节点父级不存在')
            for side in ('in', 'out'):
                need(isinstance(node.get(side), list), label + ' 节点接口值缺失')
                for socket in node[side]:
                    need(isinstance(socket, list) and len(socket) == 3 and type(socket[0]) is int and socket[0] >= 0
                         and isinstance(socket[1], str), label + ' 节点接口值格式错误')
        for link in value['links']:
            need(isinstance(link, list) and len(link) == 4 and link[0] in names and link[2] in names
                 and type(link[1]) is int and link[1] >= 0 and type(link[3]) is int and link[3] >= 0, label + ' 节点连线无效')
        need(isinstance(value.get('link_mute'), list) and len(value['link_mute']) == len(value['links'])
             and all(type(v) is bool for v in value['link_mute']), label + ' 节点连线开关不完整')
        if 'link_order' in value:
            need(isinstance(value['link_order'], list) and len(value['link_order']) == len(value['links'])
                 and all(type(v) is int and v >= 0 for v in value['link_order']), label + ' 节点多输入顺序不完整')
    for name, curve in feature['curves'].items():
        need(isinstance(curve.get('state'), dict) and isinstance(curve.get('splines'), list), name + ' 曲线结构不完整')
        state(curve['state'], name)
        need(curve.get('type', 'CURVE') in ('CURVE', 'FONT'), name + ' 曲线数据类型无效')
        need(curve['state']['props'].get('dimensions') in ('2D', '3D'), name + ' 曲线维度缺失')
        mapping(curve.get('custom'), name + '.custom')
        need(isinstance(curve.get('materials'), list), name + ' 曲线材质缺失')
        need(all(m is None or m in data['materials'] for m in curve['materials']), name + ' 曲线材质引用缺失')
        if curve.get('type') == 'FONT':
            mapping(curve.get('text'), name + '.text')
            need(isinstance(curve['state']['props'].get('body'), str), name + ' 文字内容缺失')
            need(isinstance(curve['text'].get('boxes'), list) and curve['text']['boxes'], name + ' 文字布局缺失')
            need(isinstance(curve['text'].get('format'), list)
                 and len(curve['text']['format']) == len(curve['state']['props']['body']), name + ' 字符样式不完整')
            for item in curve['text']['boxes'] + curve['text']['format']:
                mapping(item, name + '.text.item')
            need(not curve['splines'], name + ' 文字不应带曲线样条')
        for spline in curve['splines']:
            mapping(spline.get('props'), name + '.spline.props')
            need(spline.get('type') in ('POLY', 'BEZIER', 'NURBS'), name + ' 样条类型不正确')
            need(isinstance(spline.get('points'), list) and isinstance(spline.get('bezier_points'), list), name + ' 缺少曲线控制点')
            points = spline['bezier_points'] if spline['type'] == 'BEZIER' else spline['points']
            dimensions = 3 if spline['type'] == 'BEZIER' else 4
            need(bool(points), name + ' 曲线控制点为空')
            for point in points:
                need(isinstance(point.get('co'), list) and len(point['co']) == dimensions, name + ' 控制点坐标不完整')
    for obj in objects.values():
        if obj['type'] in ('CURVE', 'FONT'):
            need(obj['data'] in feature['curves']
                 and feature['curves'][obj['data']].get('type', 'CURVE') == obj['type'], obj['name'] + ' 曲线或文字的数据类型不匹配')
    for name, font in feature.get('fonts', {}).items():
        mapping(font, name + '.font')
        need(type(font.get('builtin')) is bool, name + ' 字体来源缺失')
        if not font['builtin']:
            need(isinstance(font.get('bytes'), str) and isinstance(font.get('suffix'), str), name + ' 字体资源缺失')
            need(not any(c in font['suffix'] for c in ('/', '\\', ':', '\x00')), name + ' 字体扩展名无效')
            try:
                base64.b64decode(font['bytes'], validate=True)
            except (ValueError, binascii.Error):
                need(False, name + ' 字体编码无效')
    for name, key in feature['shape_keys'].items():
        need(key.get('name') == name and key.get('owner') in objects, name + ' 形态键所属物体不存在')
        reference(key.get('data'))
        owner = objects[key['owner']]
        state(key.get('state'), name)
        mapping(key.get('custom'), name + '.custom')
        need(key['data']['name'] == owner['data'], name + ' 形态键模型不对应')
        need(isinstance(key.get('blocks'), list) and key['blocks'], name + ' 形态键数据为空')
        names = [b.get('name') for b in key['blocks']]
        need(all(isinstance(n, str) for n in names) and len(names) == len(set(names)), name + ' 形态键名称不完整或重复')
        lengths = set()
        for block in key['blocks']:
            state(block.get('state'), name + '.' + block['name'])
            need(block.get('relative_key') in names, name + ' 相对形态键引用缺失')
            need(isinstance(block.get('points'), list), name + ' 缺少形态键坐标')
            lengths.add(len(block['points']))
            for point in block['points']:
                need(isinstance(point.get('co'), list) and len(point['co']) == 3, name + ' 形态键坐标不完整')
        need(len(lengths) == 1, name + ' 形态键坐标数量不一致')
        if owner['type'] == 'MESH':
            need(lengths == {len(data['meshes'][owner['data']]['v']) // 3}, name + ' 形态键坐标数量与模型不同')
    for name, mesh in feature['meshes'].items():
        need(name in data['meshes'], name + ' 扩展网格缺少基础数据')
        need(isinstance(mesh.get('attributes'), list), name + ' 缺少网格属性')
        mapping(mesh.get('custom'), name + '.custom')
        need('normals' in mesh, name + ' 缺少法线字段')
        base = data['meshes'][name]
        counts = {'POINT': len(base['v']) // 3, 'EDGE': len(base['edges']) // 2,
                  'FACE': len(base['lt']), 'CORNER': len(base['pv'])}
        for attr in mesh['attributes']:
            need(isinstance(attr.get('name'), str) and isinstance(attr.get('values'), list), name + ' 网格属性结构不完整')
            need(isinstance(attr.get('type'), str), name + ' 网格属性缺少类型')
            need(attr.get('domain') in counts and len(attr['values']) == counts[attr['domain']], name + ' 网格属性数量不匹配')
        if mesh.get('normals') is not None:
            need(isinstance(mesh['normals'], list) and len(mesh['normals']) == counts['CORNER'], name + ' 自定义法线数量不匹配')
    for name, record in feature['objects'].items():
        need(name in objects, name + ' 扩展物体不存在')
        mapping(record.get('custom'), name + '.custom')
        for key in ('modifiers', 'constraints'):
            need(isinstance(record.get(key), list), name + ' 缺少 ' + key)
        need(isinstance(record.get('pose_constraints'), dict), name + ' 缺少骨骼约束表')
        mapping(record.get('pose_state'), name + '.pose_state')
        mapping(record.get('bone_custom'), name + '.bone_custom')
        bones = {b['name'] for b in data['armatures'][objects[name]['data']]['bones']} if objects[name]['type'] == 'ARMATURE' else set()
        need(set(record['pose_state']) == set(record['pose_constraints']) == set(record['bone_custom']) == bones,
             name + ' 骨骼姿态或自定义属性有遗漏')
        for bone, pose in record['pose_state'].items():
            mapping(pose.get('props'), name + '.' + bone + '.props')
            mapping(pose.get('custom'), name + '.' + bone + '.custom')
            need(all(key in pose['props'] for key in ('location', 'rotation_mode', 'scale')), name + ' 骨骼姿态不完整')
        for values in record['bone_custom'].values():
            mapping(values, name + '.bone_custom')
        mods = objects[name]['mods']
        need(len(mods) == len(record['modifiers']), name + ' 修改器数量不匹配')
        for base, mod in zip(mods, record['modifiers']):
            need(base['name'] == mod.get('name') and base['type'] == mod.get('type'), name + ' 修改器顺序不匹配')
            state(mod.get('state'), name + '.' + mod['name'])
            mapping(mod.get('custom'), name + '.modifier.custom')
            if mod['type'] == 'NODES':
                group = mod['state']['ptr'].get('node_group')
                if group:
                    need(group['table'] == 'node_groups' and groups[group['name']]['type'] == 'GeometryNodeTree', name + ' 几何修改器的节点树类型不匹配')
            need(isinstance(mod.get('panels', []), list), name + ' 修改器面板格式无效')
        for item in record['constraints']:
            constraint(item, name)
        for bone, items in record['pose_constraints'].items():
            need(isinstance(items, list), name + '.' + bone + ' 约束列表缺失')
            for item in items:
                constraint(item, name + '.' + bone)
    need(set(feature['objects']) <= set(objects), '扩展物体表存在多余引用')
    need({name for name, obj in objects.items() if not obj.get('unlinked')} <= set(feature['objects']), '扩展物体表有遗漏')
    for name, group in groups.items():
        need(group.get('type') in ('ShaderNodeTree', 'GeometryNodeTree'), name + ' 节点组类型不支持')
        need(isinstance(group.get('interface'), list) and isinstance(group.get('tree'), dict), name + ' 节点组结构缺失')
        mapping(group.get('props'), name + '.props')
        mapping(group.get('custom'), name + '.custom')
        tree(group['tree'], name)
        for i, item in enumerate(group['interface']):
            need(item.get('type') in ('SOCKET', 'PANEL'), name + ' 节点接口类型不正确')
            parent = item.get('parent')
            need(parent is None or type(parent) is int and 0 <= parent < i and group['interface'][parent]['type'] == 'PANEL', name + ' 节点接口父级不存在')
            need(isinstance(item.get('name'), str), name + ' 节点接口缺少名称')
            state(item.get('state'), name + '.interface')
            if item['type'] == 'SOCKET':
                need(item.get('in_out') in ('INPUT', 'OUTPUT') and isinstance(item.get('socket_type'), str)
                     and isinstance(item.get('identifier'), str), name + ' 节点接口定义缺失')
    for owner in list(data['materials'].values()) + list(data['lights'].values()) + ([data['world']] if data.get('world') else []):
        if owner.get('tree') is not None:
            tree(owner['tree'], '着色节点')
    for name, image in feature['images'].items():
        mapping(image.get('props'), name + '.props')
        mapping(image.get('colorspace'), name + '.colorspace')
        need(image.get('source') in ('GENERATED', 'FILE'), name + ' 图像类型不支持')
        if image['source'] == 'GENERATED':
            need(isinstance(image.get('size'), list) and len(image['size']) == 2
                 and all(type(v) is int and v > 0 for v in image['size']), name + ' 图像尺寸缺失')
            need(type(image.get('alpha')) is bool and type(image.get('float_buffer')) is bool, name + ' 图像通道定义缺失')
            need(isinstance(image.get('pixels'), list) and len(image['pixels']) == image['size'][0] * image['size'][1] * 4,
                 name + ' 图像像素数量不完整')
        else:
            need(isinstance(image.get('bytes'), str) and isinstance(image.get('suffix'), str), name + ' 图像资源缺失')
            need(not any(v in image['suffix'] for v in ('/', '\\', ':', '\x00')), name + ' 图像扩展名无效')
            try:
                base64.b64decode(image['bytes'], validate=True)
            except (ValueError, binascii.Error):
                need(False, name + ' 图像编码无效')
    for item in feature['data_states']:
        reference(item.get('owner'))
        state(item.get('state'), '数据属性')
        mapping(item.get('custom'), '数据自定义属性')
    for animation in feature['animations']:
        reference(animation.get('owner'))
        mapping(animation.get('props'), '动画设置')
        need('active_track' in animation, '动画缺少活动轨道')
        need('action' in animation, '动画缺少动作字段')
        action(animation['action'], '主动作')
        need(isinstance(animation.get('tracks'), list) and isinstance(animation.get('drivers'), list), '动画结构不完整')
        for track in animation['tracks']:
            need(isinstance(track.get('name'), str), '动画轨道缺少名称')
            mapping(track.get('props'), '动画轨道设置')
            need(isinstance(track.get('strips'), list), '动画轨道缺少片段')
            for strip in track['strips']:
                need(isinstance(strip.get('action'), dict) and isinstance(strip['action'].get('curves'), list), '动画片段缺少动作')
                action(strip['action'], '轨道动作')
                mapping(strip.get('props'), '动画片段设置')
                need(isinstance(strip.get('name'), str) and isinstance(strip.get('modifiers'), list)
                     and 'frame_start' in strip['props'], '动画片段定义缺失')
                fcurves(strip.get('fcurves'), '动画片段曲线')
        fcurves(animation['drivers'], '驱动曲线')
        for fc in animation['drivers']:
            driver = fc.get('driver')
            mapping(driver, '驱动器')
            need(isinstance(driver.get('type'), str) and isinstance(driver.get('expression'), str)
                 and type(driver.get('use_self')) is bool and isinstance(driver.get('variables'), list), '驱动器设置缺失')
            for variable in driver['variables']:
                need(isinstance(variable.get('name'), str) and isinstance(variable.get('type'), str)
                     and isinstance(variable.get('targets'), list), '驱动变量缺失')
                for target in variable['targets']:
                    need(isinstance(target.get('id_type'), str) and 'id' in target, '驱动目标缺失')
                    if target['id'] is not None:
                        reference(target['id'])
                    mapping(target.get('props'), '驱动目标设置')
    return {'version': 2, 'capabilities': feature['capabilities'],
            'curves': len(feature['curves']), 'shape_keys': len(feature['shape_keys'])}
