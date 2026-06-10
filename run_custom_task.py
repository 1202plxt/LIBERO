import os
import imageio
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path

def main():
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite_name = "libero_custom"
    task_suite = benchmark_dict[task_suite_name]()

    task_id = 0
    task = task_suite.get_task(task_id)
    task_name = task.name
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    print(f"[info] retrieving task {task_name} from suite {task_suite_name}")
    print(f"[info] BDDL file: {task_bddl_file}")

    # Init environment
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": 256,
        "camera_widths": 256
    }

    # Use environment without init states to use random or BDDL defined init states
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)
    env.reset()

    print("[info] environment reset successful, rendering frames...")

    frames = []

    # 录制前几帧作为视频
    dummy_action = [0.0] * 7  # 假设是7DoF机械臂
    for step in range(50):
        # 提取相机观测，默认会返回 'agentview_image'
        obs, reward, done, info = env.step(dummy_action)
        if "agentview_image" in obs:
            img = obs["agentview_image"]
            # imageio needs HxWxC
            frames.append(img[::-1]) # sometimes image is upside down, we will check

    env.close()

    if len(frames) > 0:
        video_path = f"{task_name}_episode.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"[info] Video saved successfully to {video_path}")
    else:
        print("[error] No frames were captured.")

if __name__ == "__main__":
    main()
