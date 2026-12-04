#!/usr/bin/env python3
"""CaféGuard PR Raspberry Pi live camera inference + repeatable CPU benchmark.

Examples:
 python3 cafeguard_pi_camera.py --model cafeguard_int8_ptq.tflite --benchmark 100 --frames 200
 python3 cafeguard_pi_camera.py --model cafeguard_fp32.tflite --camera usb --show

Requires a Raspberry Pi-compatible LiteRT interpreter (ai-edge-litert or tflite-runtime),
NumPy, Pillow, and either Picamera2 (CSI Pi camera) or OpenCV (USB camera).
"""
import argparse
import json
import time
import csv
from pathlib import Path
from collections import deque
import numpy as np
from PIL import Image, ImageOps


def get_interpreter(model, threads):
    errors = []
    for module in ('ai_edge_litert.interpreter', 'tflite_runtime.interpreter'):
        try:
            interpreter = __import__(module, fromlist=['Interpreter']).Interpreter(
                model_path=str(model), num_threads=threads)
            interpreter.allocate_tensors()
            return interpreter, module
        except (ImportError, OSError) as exc:
            errors.append(f'{module}: {exc}')
    try:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=str(model), num_threads=threads)
        interpreter.allocate_tensors()
        return interpreter, 'tensorflow.lite'
    except (ImportError, OSError) as exc:
        errors.append(f'tensorflow.lite: {exc}')
    raise RuntimeError('No compatible TFLite/LiteRT runtime found.\n'+'\n'.join(errors))


def open_camera(preference):
    if preference in ('auto','pi'):
        try:
            from picamera2 import Picamera2
            camera = Picamera2()
            camera.configure(camera.create_preview_configuration(
                main={'size': (640, 480), 'format': 'RGB888'}))
            camera.start()
            time.sleep(0.5)
            return camera, 'pi'
        except (ImportError, OSError, RuntimeError) as exc:
            if preference == 'pi':
                raise RuntimeError(f'Could not start Pi camera: {exc}') from exc
            print('Pi Camera unavailable; trying USB:', exc)
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError('USB camera requires OpenCV; install python3-opencv.') from exc
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Could not open Pi Camera or USB /dev/video0')
    return cap, 'usb'


def capture_rgb(cam, camera_type):
    if camera_type == 'pi':
        rgb = cam.capture_array()
        # The PiCamera2 RGB888 output is requested explicitly above.
        return np.asarray(rgb)[..., :3]
    import cv2
    success, bgr = cam.read()
    if not success: raise RuntimeError('Camera failed to return a frame')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def prep(rgb, input_info):
    height,width = input_info['shape'][1:3]
    if len(input_info['shape'])!=4 or input_info['shape'][-1]!=3:
        raise ValueError('Expected [1,height,width,3] RGB input; got '+str(input_info['shape']))
    pil = Image.fromarray(np.asarray(rgb,dtype=np.uint8),mode='RGB')
    pil = ImageOps.fit(pil,(int(width),int(height)),method=Image.Resampling.BILINEAR)
    x = np.asarray(pil,dtype=np.float32)[None,...]  # [0,255], no /255
    dt = input_info['dtype']
    if np.issubdtype(dt,np.integer):
        scale,zero = input_info['quantization']
        if scale <= 0: raise ValueError('Missing int8/uint8 input quantization scale')
        lim = np.iinfo(dt)
        x = np.clip(np.round(x / scale + zero),lim.min,lim.max).astype(dt)
    else:
        x = x.astype(dt)
    return x


def infer(interpreter, rgb):
    inp=interpreter.get_input_details()[0]
    out=interpreter.get_output_details()[0]
    tensor=prep(rgb,inp)
    t0=time.perf_counter()
    interpreter.set_tensor(inp['index'],tensor)
    interpreter.invoke()
    ms=1000*(time.perf_counter()-t0)
    logits=interpreter.get_tensor(out['index'])[0]
    if np.issubdtype(out['dtype'],np.integer):
        scale,zp=out['quantization']
        logits=(logits.astype(np.float32)-zp)*scale
    return np.asarray(logits,dtype=np.float32), ms


def main():
    ap=argparse.ArgumentParser(description='CaféGuard PR camera + TFLite on Raspberry Pi')
    ap.add_argument('--model', required=True,type=Path)
    ap.add_argument('--labels',default='labels.json',type=Path)
    ap.add_argument('--camera',choices=['auto','pi','usb'],default='auto')
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--benchmark',type=int,default=100,help='Run this many warmed-up inferences on the first live camera frame')
    ap.add_argument('--frames',type=int,default=100,help='Number of live camera frames to classify; 0 is indefinite')
    ap.add_argument('--show',action='store_true',help='Show a GUI window (requires a desktop)')
    args=ap.parse_args()
    if not args.model.is_file(): raise SystemExit('Missing TFLite file: '+str(args.model))
    labels=json.loads(args.labels.read_text())
    interpreter, runtime = get_interpreter(args.model,args.threads)
    print('Runtime:',runtime,'| Input:',interpreter.get_input_details()[0]['dtype'])
    cam,cam_type=open_camera(args.camera)
    try:
        frame=capture_rgb(cam,cam_type)
        for _ in range(10): infer(interpreter,frame)
        if args.benchmark > 0:
            lat=[]
            for _ in range(args.benchmark):
                _,ms=infer(interpreter,frame)
                lat.append(ms)
            result={'model':args.model.name,'samples':len(lat),'mean_ms':float(np.mean(lat)),
                    'p95_ms':float(np.percentile(lat,95)),'median_ms':float(np.median(lat)),
                    'inference_only_fps':float(1000./np.mean(lat)),
                    'model_size_mib':args.model.stat().st_size/(1024**2),
                    'camera':cam_type, 'threads':args.threads}
            try:
                import psutil
                proc=psutil.Process()
                result['process_ram_mib']=proc.memory_info().rss/(1024**2)
                result['system_cpu_percent_sample']=psutil.cpu_percent(interval=0.2)
            except ImportError:
                pass
            print('Pi benchmark (camera frame, inference-only):',json.dumps(result,indent=2))
            bench=Path('pi_benchmark_results.csv')
            existing=bench.is_file()
            with bench.open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(result))
                if not existing: writer.writeheader()
                writer.writerow(result)
        end = None if args.frames==0 else args.frames
        frames=0
        start=time.perf_counter()
        recent=deque(maxlen=30)
        cv2=None
        if args.show:
            import cv2 as cv2
        while end is None or frames < end:
            rgb=capture_rgb(cam,cam_type)
            probs,ms=infer(interpreter,rgb)
            idx=int(np.argmax(probs))
            cls=labels[idx] if idx < len(labels) else str(idx)
            confidence=float(probs[idx])
            recent.append(ms)
            frames+=1
            if frames%10==0 or frames==1:
                print(f'Frame {frames}: {cls} ({confidence:.1%}), inference {ms:.1f} ms')
            if args.show and cv2 is not None:
                bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
                cv2.putText(bgr,f'{cls} {confidence:.1%} | {ms:.0f} ms',
                    (10,35),cv2.FONT_HERSHEY_SIMPLEX,0.8,(20,220,20),2)
                cv2.imshow('CafeGuard PR (press q to exit)',bgr)
                if cv2.waitKey(1)&0xff==ord('q'): break
        elapsed=time.perf_counter()-start
        if frames:
            print(f'Processed {frames} live frames in {elapsed:.1f} sec; end-to-end FPS={frames/max(elapsed,1e-9):.2f}; mean recent inference={np.mean(recent):.1f}ms')
    finally:
        if cam_type=='pi': cam.stop()
        else: cam.release()
        if args.show:
            import cv2
            cv2.destroyAllWindows()


if __name__=='__main__':
    main()
