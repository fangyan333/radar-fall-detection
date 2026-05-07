import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 显式导入
from matplotlib.projections import register_projection

# --- 1. 参数配置 ---
RANGE_RES = 0.259   # 距离分辨率
N_SAMPLES = 256     # 采样点数
FILES = [
    'Chip0_Rx0_RadarData.dat', 'Chip0_Rx1_RadarData.dat', 
    'Chip1_Rx2_RadarData.dat', 'Chip1_Rx3_RadarData.dat'
]

def generate_3d_points():
    """解析 4 通道原始数据并计算 3D 坐标"""
    try:
        channels = [np.fromfile(f, dtype=np.int16) for f in FILES]
    except Exception as e:
        print(f"文件读取失败: {e}")
        return None

    min_len = min(len(d) for d in channels)
    num_chirps = min_len // N_SAMPLES
    points = []

    for c in range(num_chirps):
        # 提取帧并做 FFT
        frame = np.array([ch[c*N_SAMPLES : (c+1)*N_SAMPLES] for ch in channels])
        r_fft = np.fft.fft(frame, axis=-1)[:, :N_SAMPLES//2]
        
        # 在 0.5m-1.5m 范围内找能量最大的点
        search_bins = range(2, 8) 
        energies = np.sum(np.abs(r_fft[:, search_bins]), axis=0)
        r_bin = search_bins[np.argmax(energies)]
        
        # AoA 相位计算 (2x2 布局)
        s0, s1, s2, s3 = r_fft[:, r_bin]
        azim = np.arcsin(np.clip(np.angle(s1 * np.conj(s0)) / np.pi, -1, 1))
        elev = np.arcsin(np.clip(np.angle(s2 * np.conj(s0)) / np.pi, -1, 1))
        
        R = r_bin * RANGE_RES
        x = R * np.cos(elev) * np.sin(azim)
        y = R * np.cos(elev) * np.cos(azim)
        z = R * np.sin(elev)
        points.append([x, y, z, c])
    return np.array(points)

def main():
    p = generate_3d_points()
    if p is None or len(p) == 0:
        print("没有处理到有效点云数据")
        return

    # --- 强力注册 3D 投影 ---
    fig = plt.figure(figsize=(10, 8))
    
    # 尝试多种方式唤醒 3D 引擎
    try:
        # 方式 1: 直接尝试创建
        ax = fig.add_subplot(111, projection='3d')
    except ValueError:
        # 方式 2: 如果失败，手动从 axes3d 模块获取类并注册
        from mpl_toolkits.mplot3d import axes3d
        register_projection(axes3d.Axes3D)
        ax = fig.add_subplot(111, projection='3d')

    # 绘图逻辑
    scatter = ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=p[:, 3], cmap='viridis', s=30)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('ICL1122 Radar 3D Point Cloud')
    
    # 设置合理观察视角
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(0.4, 1.6)
    ax.set_zlim(-0.6, 0.6)
    
    plt.colorbar(scatter, label='Frame Index')
    print("绘制完成，正在弹出窗口...")
    plt.show()

if __name__ == "__main__":
    main()