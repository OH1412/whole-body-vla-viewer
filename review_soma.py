"""Linear blend skinning of the SOMA mesh supplied with BONES-SEED (Y-up, cm)."""
import json
import re

import numpy as np
from scipy.sparse import coo_matrix
from PIL import Image
from functools import lru_cache


class SomaSkin:
    def __init__(self, path):
        source = path.read_text()
        def field(key):
            match = re.search(r'^\s*[^\n=]*?\s' + re.escape(key) + r' = \[([^\]]*)\]',source,re.M)
            if not match:
                raise ValueError(f'SOMA USD 缺少 {key}')
            return match[1]
        def numbers(key, dtype=np.float32):
            return np.fromstring(field(key).translate(str.maketrans({'(':'',')':''})),sep=',',dtype=dtype)
        names = json.loads('['+field('joints')+']')
        skin_names = json.loads('['+field('skel:joints')+']')
        self.names = [j.rsplit('/',1)[-1] for j in skin_names]
        self.body = set(self.names)
        binds = numbers('bindTransforms').reshape(-1,4,4).transpose(0,2,1)
        inverse = np.linalg.inv(binds[[names.index(j) for j in skin_names]])
        vertices = numbers('points').reshape(-1,3)
        faces = numbers('faceVertexIndices',np.int32)
        counts = numbers('faceVertexCounts',np.int32)
        start = np.cumsum(counts)-counts
        self.faces = np.ascontiguousarray(np.concatenate([
            np.column_stack((faces[first],faces[first+k],faces[first+k+1]))
            for k in range(1,counts.max()-1) for first in [start[counts>k+1]]
        ]),dtype=np.uint32)
        a,b,c = vertices[self.faces].transpose(1,0,2)
        face_normals = np.cross(b-a,c-a)
        normals = np.zeros_like(vertices)
        for idx in self.faces.T:
            np.add.at(normals,idx,face_normals)
        normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
        weights = numbers('primvars:skel:jointWeights').reshape(len(vertices),-1)
        indices = numbers('primvars:skel:jointIndices',np.int32).reshape(weights.shape)
        verts, slots = np.nonzero(weights)
        joints = indices[verts,slots]
        weight = weights[verts,slots,None]
        self.position = self.influences(vertices,inverse,joints,verts,weight,True)
        self.normal = self.influences(normals,inverse,joints,verts,weight,False)

    def influences(self, values, inverse, joints, verts, weight, positions):
        local = np.einsum('nij,nj->ni',inverse[joints,:3,:3],values[verts])
        if positions:
            local = np.column_stack((local+inverse[joints,:3,3],np.ones(len(verts),np.float32)))
        width = local.shape[1]
        col = joints[:,None]*width + np.arange(width)
        return coo_matrix(((local*weight).ravel(),(np.repeat(verts,width),col.ravel())),
                          shape=(len(values),len(self.names)*width)).tocsr()

    @lru_cache(maxsize=16)
    def prop_nodes(self, names, props):
        labels = {re.sub(r'[^a-z0-9]', '', name.lower()) for name in props}
        return [i for i,name in enumerate(names) if name not in self.body and not name.endswith('_end')
                and (re.match(r'^(prop|object)(?:$|[_:.0-9]|(?-i:[A-Z]))',name,re.I)
                     or re.sub(r'[^a-z0-9]', '', name.lower()) in labels)]

    def deform(self, skeleton, frame, props):
        if not hasattr(skeleton,'skin_map'):
            skeleton.skin_map = [skeleton.names.index(name) for name in self.names]
        pos, rot = skeleton.pose(frame)
        order = skeleton.skin_map
        basis = rot[order].transpose(0,2,1).astype(np.float32)
        matrices = np.concatenate((basis,pos[order,None,:].astype(np.float32)),axis=1)
        nodes = self.prop_nodes(tuple(skeleton.names),tuple(props))
        markers = [(pos[j],rot[j]) for j in nodes if np.isfinite(pos[j]).all() and np.isfinite(rot[j]).all()]
        return self.position @ matrices.reshape(-1,3), self.normal @ basis.reshape(-1,3), markers


class ClayView:
    def __init__(self, path):
        import glfw
        from OpenGL import GL
        self.skin = SomaSkin(path)
        self.gl, self.glfw = GL, glfw
        if not glfw.init():
            raise RuntimeError('无法创建 SOMA 图形上下文')
        glfw.window_hint(glfw.VISIBLE,glfw.FALSE)
        self.window = glfw.create_window(600,700,'SOMA',None,None)
        glfw.default_window_hints()
        if not self.window:
            raise RuntimeError('无法创建 SOMA 离屏窗口')

    def render(self, skeleton, frame, width, height, color, props=()):
        gl, glfw = self.gl,self.glfw
        vertices,normals,markers = self.skin.deform(skeleton,frame,props)
        if not np.isfinite(vertices).all():
            raise ValueError('本帧蒙皮关节含无效数值')
        ratio = min(1.,600/max(1,width),700/max(1,height))
        w,h = max(1,int(width*ratio)),max(1,int(height*ratio))
        previous = glfw.get_current_context()
        glfw.make_context_current(self.window)
        try:
            gl.glViewport(0,0,w,h)
            gl.glClearColor(.028,.055,.105,1.)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT|gl.GL_DEPTH_BUFFER_BIT)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glLoadIdentity()
            # Keep scale stable when the actor crouches. Expand only for a wide pose.
            low,high = vertices.min(0),vertices.max(0)
            for pos,_ in markers:
                low,high = np.minimum(low,pos-6),np.maximum(high,pos+6)
            dx,dy,dz = high-low
            half = max(105.,(dx*.87+dz*.5)*.56*h/w,dy*.55)
            gl.glOrtho(-half*w/h,half*w/h,-half,half,-600,600)
            gl.glMatrixMode(gl.GL_MODELVIEW)
            gl.glLoadIdentity()
            gl.glEnable(gl.GL_LIGHTING)
            gl.glEnable(gl.GL_LIGHT0)
            gl.glEnable(gl.GL_NORMALIZE)
            gl.glLightfv(gl.GL_LIGHT0,gl.GL_POSITION,(-.48,.78,1.,0.))
            gl.glLightfv(gl.GL_LIGHT0,gl.GL_AMBIENT,(.34,.34,.36,1.))
            gl.glMaterialfv(gl.GL_FRONT_AND_BACK,gl.GL_AMBIENT_AND_DIFFUSE,(*color,1.))
            gl.glRotatef(8.,1.,0.,0.)
            gl.glRotatef(30.,0.,1.,0.)
            center = (high+low)*.5
            gl.glTranslatef(*(-center))
            gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
            gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
            gl.glVertexPointer(3,gl.GL_FLOAT,0,vertices)
            gl.glNormalPointer(gl.GL_FLOAT,0,normals)
            gl.glDrawElements(gl.GL_TRIANGLES,self.skin.faces.size,gl.GL_UNSIGNED_INT,self.skin.faces)
            if markers:
                gl.glDisable(gl.GL_LIGHTING)
                gl.glLineWidth(2.)
                gl.glBegin(gl.GL_LINES)
                for pos,rotation in markers:
                    for axis,color in zip(rotation.T,((1.,.4,.35),(.4,1.,.5),(.4,.7,1.))):
                        gl.glColor3f(*color)
                        gl.glVertex3f(*pos)
                        gl.glVertex3f(*(pos+axis*6))
                gl.glEnd()
            gl.glPixelStorei(gl.GL_PACK_ALIGNMENT,1)
            pixels = gl.glReadPixels(0,0,w,h,gl.GL_RGB,gl.GL_UNSIGNED_BYTE)
            return Image.frombytes('RGB',(w,h),pixels,'raw','RGB',0,-1)
        finally:
            glfw.make_context_current(previous)

    def close(self):
        self.glfw.destroy_window(self.window)
