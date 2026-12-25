"""Flatten supported static shader groups into the unchanged reference JSON.

The original reconstruct.py is not changed. This adapter runs only in an
isolated Blender export process and never saves changes to the user's blend.
"""
from copy import deepcopy
import hashlib
import math


class NeedsAdapter(ValueError):
    pass


def flatten(codec, tree):
    """Resolve group boundaries as links/defaults without altering node data."""
    original = getattr(codec, '_original_dump_tree', codec.dump_tree)
    nodes, links, contexts = [], [], []

    def animated(nt):
        ad = nt.animation_data
        return bool(ad and (codec.fcurves_of(nt) or ad.drivers or any(t.strips for t in ad.nla_tracks)))

    def context(nt, parent=None, group=None, route=(), ancestors=()):
        if nt is None or nt.bl_idname != 'ShaderNodeTree':
            raise NeedsAdapter('目前仅适配普通材质和环境光节点组')
        if nt.as_pointer() in ancestors or len(route) > 32:
            raise NeedsAdapter('节点组循环引用或嵌套过深')
        if animated(nt):
            raise NeedsAdapter('节点组或所在节点树带有动画/驱动，仍需保留动画关系的适配')
        specs = {n['name']: n for n in original(nt)['nodes']}
        ctx = {'tree': nt, 'parent': parent, 'group': group, 'route': route,
               'specs': specs, 'children': {}, 'names': {}, 'incoming': {}}
        contexts.append(ctx)
        for link in nt.links:
            if link.is_muted or not link.is_valid:
                raise NeedsAdapter('节点组含静音或无效连接，尚不能安全展开')
            boundary = link.from_node.type in ('GROUP', 'GROUP_INPUT') or link.to_node.type in ('GROUP', 'GROUP_OUTPUT')
            if boundary and link.from_socket.type != link.to_socket.type:
                raise NeedsAdapter('节点组接口包含隐式类型转换，尚不能安全展开')
            key = (link.to_node.name, link.to_socket.identifier)
            if key in ctx['incoming']:
                raise NeedsAdapter('同一输入有多个连接，尚不能安全展开')
            ctx['incoming'][key] = link
        for index, node in enumerate(nt.nodes):
            if node.type == 'GROUP':
                if node.mute:
                    raise NeedsAdapter('节点组已静音，尚需保留其旁路连接的适配')
                refs = codec._ptrs(node, ('parent', 'node_tree'))
                if refs:
                    raise NeedsAdapter('节点还引用其他资源：'+node.name)
                child = context(node.node_tree, ctx, node, route+(node.name,), ancestors+(nt.as_pointer(),))
                ctx['children'][node.name] = child
            elif node.type not in ('GROUP_INPUT', 'GROUP_OUTPUT'):
                if node.bl_idname == 'ShaderNodeScript' or codec._ptrs(node, ('parent',)):
                    raise NeedsAdapter('节点含图像或其他未保存的资源：'+node.name)
                name = node.name
                if route:
                    digest = hashlib.sha256(repr(route+(node.name,)).encode()).hexdigest()[:20]
                    name = '__group_'+digest+'_'+str(index)
                ctx['names'][node.name] = name
        return ctx

    root = context(tree)

    def corresponding(collection, identifier):
        found = [s for s in collection if s.identifier == identifier]
        if len(found) != 1:
            raise NeedsAdapter('节点组接口无法唯一匹配：'+identifier)
        return found[0]

    def literal(value):
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float) and math.isfinite(value):
            return value
        if isinstance(value, (list, tuple)):
            return [literal(x) for x in value]
        raise NeedsAdapter('节点组接口包含不支持的资源值')

    def input_source(ctx, node, socket, stack=()):
        key = (id(ctx), node.name, socket.identifier)
        if key in stack:
            raise NeedsAdapter('节点连接形成循环，不能安全展开')
        link = ctx['incoming'].get((node.name, socket.identifier))
        if link is None:
            return ('value', literal(codec.sock_val(socket)))
        return output_source(ctx, link.from_node, link.from_socket, stack+(key,))

    def output_source(ctx, node, socket, stack):
        if node.type == 'GROUP_INPUT':
            if ctx['parent'] is None:
                raise NeedsAdapter('节点组输入缺少对应的外层实例')
            target = corresponding(ctx['group'].inputs, socket.identifier)
            return input_source(ctx['parent'], ctx['group'], target, stack)
        if node.type == 'GROUP':
            child = ctx['children'][node.name]
            outputs = [n for n in child['tree'].nodes if n.type == 'GROUP_OUTPUT']
            active = [n for n in outputs if n.is_active_output]
            if len(active) != 1:
                raise NeedsAdapter('节点组未找到唯一的有效输出')
            target = corresponding(active[0].inputs, socket.identifier)
            return input_source(child, active[0], target, stack)
        if node.type == 'GROUP_OUTPUT':
            raise NeedsAdapter('节点组输出被用作普通输出源')
        return ('link', ctx['names'][node.name], list(node.outputs).index(socket))

    for ctx in contexts:
        for node in ctx['tree'].nodes:
            if node.name not in ctx['names']:
                continue
            spec = deepcopy(ctx['specs'][node.name])
            spec['name'] = ctx['names'][node.name]
            if ctx['route'] and not spec['label']:
                spec['label'] = node.name
            values = {entry[0]: entry for entry in spec['in']}
            for index, socket in enumerate(node.inputs):
                result = input_source(ctx, node, socket)
                if result[0] == 'link':
                    links.append([result[1], result[2], spec['name'], index])
                elif result[1] is not None and hasattr(socket, 'default_value'):
                    values[index] = [index, socket.identifier, result[1]]
            spec['in'] = [values[k] for k in sorted(values)]
            nodes.append(spec)
    if len({n['name'] for n in nodes}) != len(nodes):
        raise NeedsAdapter('展开后的节点名称冲突，尚不能安全保存')
    return {'nodes': nodes, 'links': links}


def install(codec):
    """Install export hooks; keep the codec file and packaged restorer byte-identical."""
    if getattr(codec, '_static_shader_groups_installed', False):
        return codec
    codec._original_dump_tree = codec.dump_tree
    original_audit = codec.audit
    original_ptrs = codec._ptrs

    def dump_tree(tree):
        if tree is None:
            return None
        if not any(n.type == 'GROUP' for n in tree.nodes):
            return codec._original_dump_tree(tree)
        return flatten(codec, tree)

    def audit():
        roots = [(m.name, m.node_tree) for m in codec.bpy.data.materials if m.users and m.use_nodes]
        roots += [(l.name, l.node_tree) for l in codec.bpy.data.lights if l.users and l.use_nodes]
        sc = codec.bpy.context.scene
        if sc.world and sc.world.use_nodes:
            roots.append((sc.world.name, sc.world.node_tree))
        supported = set()
        errors = []
        for name, tree in roots:
            if any(n.type == 'GROUP' for n in tree.nodes):
                try:
                    flatten(codec, tree)
                    supported.add(tree.as_pointer())
                except NeedsAdapter as exc:
                    errors.append(name+'：'+str(exc))
        def ptrs(value, skip=()):
            if (getattr(value, 'type', None) == 'GROUP'
                    and value.id_data.as_pointer() in supported):
                skip = tuple(skip)+('node_tree',)
            return original_ptrs(value, skip)
        codec._ptrs = ptrs
        try:
            return original_audit()+errors
        finally:
            codec._ptrs = original_ptrs

    codec.dump_tree = dump_tree
    codec.audit = audit
    codec._static_shader_groups_installed = True
    return codec
