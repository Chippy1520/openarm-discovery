"""ROS 2 input-only recorder. No publisher, action client or controller connection."""
import argparse
import time
from pathlib import Path
import numpy as np
from .sensor_io import recorder_config, measured_q


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('rgb','depth','joints','config','out'): p.add_argument('--'+k,required=True)
    p.add_argument('--frames',type=int,default=100); p.add_argument('--timeout',type=float,default=60.)
    a=p.parse_args(); cfg=recorder_config(a.config); out=Path(a.out)
    if out.exists() or not 2<=a.frames<=600: p.error('new file, 2..600 frames required')
    import cv2
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    import message_filters as mf
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image, JointState
    from .world import WorldModel
    K=np.asarray(cfg['K_640x360'],float); T=np.asarray(cfg['T_base_camera'],float)
    # Pixel-center convention for the same fixed optical projection at 1/4 size.
    K=K.copy(); K[:2,:]*=.25; K[:2,2]+=(.25-1)/2
    WorldModel(K,T)  # reject invalid rigid calibration before subscribing
    rows=[]; survey=[]; bridge=CvBridge(); rclpy.init(); node=rclpy.create_node('pg1_read_only_recorder')
    def stamp(m): s=m.header.stamp; return s.sec+s.nanosec*1e-9
    def receive(im,z,j):
        if len(rows)>=a.frames: return
        if im.header.frame_id!=cfg['color_optical_frame'] or z.header.frame_id!=im.header.frame_id:
            raise ValueError('registered depth must use the calibrated color optical frame')
        ts=[stamp(m) for m in (im,z,j)]
        if min(ts)<=0 or max(ts)-min(ts)>.012: raise ValueError('bad stamps or >12 ms sensor skew')
        if rows and not .040 <= ts[0]-rows[-1][0] <= .060:
            raise ValueError('not consecutive 20 Hz exposures; start a new recording')
        if im.encoding not in ('rgb8','bgr8') or z.encoding!='16UC1': raise ValueError('expected RGB8/BGR8 and depth in mm')
        rgb=bridge.imgmsg_to_cv2(im,'rgb8'); depth=bridge.imgmsg_to_cv2(z,'passthrough')
        if rgb.shape!=(360,640,3) or depth.shape!=(360,640): raise ValueError('use aligned rectified 640x360 streams')
        q=measured_q(j.name,j.position,cfg['joint_names'])
        if not survey: survey.extend([rgb.copy(),depth.copy()])
        rows.append((ts[0],cv2.resize(rgb,(160,90),interpolation=cv2.INTER_AREA),cv2.resize(depth,(160,90),interpolation=cv2.INTER_NEAREST_EXACT),q))
    try:
        subs=[mf.Subscriber(node,cls,topic,qos_profile=qos_profile_sensor_data) for cls,topic in zip((Image,Image,JointState),(a.rgb,a.depth,a.joints))]
        sync=mf.ApproximateTimeSynchronizer(subs,20,.012); sync.registerCallback(receive)
        deadline=time.monotonic()+a.timeout
        while rclpy.ok() and len(rows)<a.frames and time.monotonic()<deadline: rclpy.spin_once(node,timeout_sec=.1)
        if len(rows)!=a.frames: raise RuntimeError(f'only {len(rows)}/{a.frames} synchronized frames; nothing saved')
        t,rgb,z,q=map(np.stack,zip(*rows)); out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('xb') as f: np.savez_compressed(f,rgb=rgb,depth_mm=z,q=q,t=t,K=K,T_base_camera=T,survey_rgb=survey[0],survey_depth_mm=survey[1])
        print(f'{len(t)} exposures saved; no actuator interface was opened')
    finally:
        node.destroy_node(); rclpy.shutdown()

if __name__=='__main__': main()
