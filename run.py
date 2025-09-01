# import concurrent.futures
# import subprocess
# import sys

# def run_for_year(year):
#     for g in [2,3]:
#         command = (
#             f"python run_heiyi.py --train_end_year {year} --gpu {g}"
#         )
#         subprocess.run(command, shell=True)

# years = ['2020', '2021']
# # 使用 ProcessPoolExecutor 并行处理每个年份的任务
# with concurrent.futures.ProcessPoolExecutor() as executor:
#     # 对每个年份提交任务
#     futures = [executor.submit(run_for_year, year) for year in years]

#     # 监控所有年份任务的完成状态
#     for future in concurrent.futures.as_completed(futures):
#         if future.exception() is not None:
#             print(f"Year execution failed with error: {future.exception()}")
#         else:
#             print("Year executed successfully.")

import concurrent.futures
import subprocess
import os

def run_year_on_gpu(year: str, gpu_id: int):
    """在指定GPU上执行年度任务"""
    try:
        # 设置GPU可见性
        # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        
        cmd = f"nohup python -u run_heiyi_fold.py --train_end_year {year} --gpu {gpu_id} >> ./logs/phi=y/kfptphiyhis256{year}.out"
        result = subprocess.run(
            cmd,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        return f"[SUCCESS] {year} 在GPU{gpu_id}完成 | 输出摘要: {result.stdout[-100:]}"
    except subprocess.CalledProcessError as e:
        return f"[ERROR] {year} 在GPU{gpu_id}失败 | 错误: {e.stderr}"

if __name__ == '__main__':
    # 配置参数
    year_gpu_mapping = {
        # '2018': 2,
        '2019': 1,
        '2020': 2, 
        '2021': 3   
    }
    
    # 创建进程池（每个GPU对应1个worker）
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=len(year_gpu_mapping.values())
    ) as executor:
        # 提交所有任务
        futures = {
            executor.submit(run_year_on_gpu, year, gpu): (year, gpu)
            for year, gpu in year_gpu_mapping.items()
        }
        
        # 实时监控进度
        for future in concurrent.futures.as_completed(futures):
            year, gpu = futures[future]
            print(future.result())