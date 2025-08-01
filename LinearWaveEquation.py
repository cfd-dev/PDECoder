import numpy as np
import matplotlib.pyplot as plt

def initial_condition(x):
    """初值条件"""
    u = np.zeros_like(x)
    mask1 = (x <= 0.2)
    mask2 = (x > 0.2) & (x <= 0.5)
    mask3 = (x > 0.5) & (x <= 0.7)
    mask4 = (x > 0.7)
    
    u[mask1] = 0.0
    u[mask2] = np.sin((x[mask2] - 0.2) * 10 * np.pi)
    u[mask3] = 7.5 * (x[mask3] - 0.5)
    u[mask4] = -1.0
    
    return u

def exact_solution(x, t, a=0.2):
    """精确解"""
    x_shifted = x - a * t
    return initial_condition(x_shifted)

def weno5_reconstruction(u, a):
    """
    WENO5重构通量
    对于方程 u_t + a*u_x = 0，通量 f = a*u
    在每个界面处重构通量
    """
    N = len(u)
    
    # WENO权重参数
    eps = 1e-6
    
    # 存储界面通量 (N+1个界面)
    flux_interface = np.zeros(N + 1)
    
    if a >= 0:  # a > 0，使用左偏重构
        u_ext = np.pad(u, (3, 3), mode='edge')
        
        for i in range(N + 1):
            # 界面i-1/2处的重构 (在扩展数组中对应索引i+3)
            j = i + 3
            
            # 三个候选模板的重构值 (左偏)
            v1 = (2*u_ext[j-2] - 7*u_ext[j-1] + 11*u_ext[j]) / 6.0
            v2 = (-u_ext[j-1] + 5*u_ext[j] + 2*u_ext[j+1]) / 6.0
            v3 = (2*u_ext[j] + 5*u_ext[j+1] - u_ext[j+2]) / 6.0
            
            # 光滑指示子
            IS1 = (13/12)*(u_ext[j-2] - 2*u_ext[j-1] + u_ext[j])**2 + \
                  (1/4)*(u_ext[j-2] - 4*u_ext[j-1] + 3*u_ext[j])**2
            IS2 = (13/12)*(u_ext[j-1] - 2*u_ext[j] + u_ext[j+1])**2 + \
                  (1/4)*(u_ext[j-1] - u_ext[j+1])**2
            IS3 = (13/12)*(u_ext[j] - 2*u_ext[j+1] + u_ext[j+2])**2 + \
                  (1/4)*(3*u_ext[j] - 4*u_ext[j+1] + u_ext[j+2])**2
            
            # WENO权重
            alpha1 = 0.1 / (eps + IS1)**2
            alpha2 = 0.6 / (eps + IS2)**2
            alpha3 = 0.3 / (eps + IS3)**2
            
            omega1 = alpha1 / (alpha1 + alpha2 + alpha3)
            omega2 = alpha2 / (alpha1 + alpha2 + alpha3)
            omega3 = alpha3 / (alpha1 + alpha2 + alpha3)
            
            # WENO重构
            u_recon = omega1*v1 + omega2*v2 + omega3*v3
            flux_interface[i] = a * u_recon
            
    else:  # a < 0，使用右偏重构
        u_ext = np.pad(u, (3, 3), mode='edge')
        
        for i in range(N + 1):
            # 界面i-1/2处的重构 (在扩展数组中对应索引i+3)
            j = i + 3
            
            # 三个候选模板的重构值 (右偏)
            v1 = (2*u_ext[j+2] - 7*u_ext[j+1] + 11*u_ext[j]) / 6.0
            v2 = (-u_ext[j+1] + 5*u_ext[j] + 2*u_ext[j-1]) / 6.0
            v3 = (2*u_ext[j] + 5*u_ext[j-1] - u_ext[j-2]) / 6.0
            
            # 光滑指示子
            IS1 = (13/12)*(u_ext[j+2] - 2*u_ext[j+1] + u_ext[j])**2 + \
                  (1/4)*(u_ext[j+2] - 4*u_ext[j+1] + 3*u_ext[j])**2
            IS2 = (13/12)*(u_ext[j+1] - 2*u_ext[j] + u_ext[j-1])**2 + \
                  (1/4)*(u_ext[j+1] - u_ext[j-1])**2
            IS3 = (13/12)*(u_ext[j] - 2*u_ext[j-1] + u_ext[j-2])**2 + \
                  (1/4)*(3*u_ext[j] - 4*u_ext[j-1] + u_ext[j-2])**2
            
            # WENO权重
            alpha1 = 0.1 / (eps + IS1)**2
            alpha2 = 0.6 / (eps + IS2)**2
            alpha3 = 0.3 / (eps + IS3)**2
            
            omega1 = alpha1 / (alpha1 + alpha2 + alpha3)
            omega2 = alpha2 / (alpha1 + alpha2 + alpha3)
            omega3 = alpha3 / (alpha1 + alpha2 + alpha3)
            
            # WENO重构
            u_recon = omega1*v1 + omega2*v2 + omega3*v3
            flux_interface[i] = a * u_recon
    
    return flux_interface

def weno_flux_derivative(u, dx, a):
    """使用WENO重构计算通量导数 du/dt = -d(f)/dx"""
    # 获取界面通量 (长度为 len(u)+1)
    flux_interface = weno5_reconstruction(u, a)
    
    # 计算通量导数 (长度与u相同)
    dfdx = np.zeros_like(u)
    
    # 对于每个网格点i，使用界面通量计算导数
    # df/dx at point i = (flux[i+1/2] - flux[i-1/2]) / dx
    for i in range(len(u)):
        if i == 0:  # 左边界
            dfdx[i] = (flux_interface[i+1] - flux_interface[i]) / dx
        elif i == len(u) - 1:  # 右边界
            dfdx[i] = (flux_interface[i] - flux_interface[i-1]) / dx
        else:  # 内部点
            dfdx[i] = (flux_interface[i] - flux_interface[i-1]) / dx
    
    return -dfdx  # 因为 du/dt = -df/dx

def rk3_step(u, dx, dt, a):
    """三阶Runge-Kutta时间积分步骤"""
    # 第一阶段
    k1 = weno_flux_derivative(u, dx, a)
    u1 = u + dt * k1
    
    # 第二阶段
    k2 = weno_flux_derivative(u1, dx, a)
    u2 = 0.75 * u + 0.25 * u1 + 0.25 * dt * k2
    
    # 第三阶段
    k3 = weno_flux_derivative(u2, dx, a)
    unew = (1.0/3.0) * u + (2.0/3.0) * u2 + (2.0/3.0) * dt * k3
    
    return unew

def upwind_scheme(u, dx, dt, a):
    """1阶迎风格式"""
    unew = u.copy()
    if a >= 0:
        for i in range(1, len(u)):
            unew[i] = u[i] - a * dt / dx * (u[i] - u[i - 1])
    else:
        for i in range(len(u) - 1):
            unew[i] = u[i] - a * dt / dx * (u[i + 1] - u[i])
    return unew

def lax_wendroff_scheme(u, dx, dt, a):
    """Lax-Wendroff格式"""
    unew = u.copy()
    for i in range(1, len(u) - 1):
        unew[i] = u[i] - a * dt / (2 * dx) * (u[i + 1] - u[i - 1]) \
                  + (a * dt / dx)**2 / 2 * (u[i + 1] - 2 * u[i] + u[i - 1])
    return unew

def muscl_scheme(u, dx, dt, a):
    """二阶TVD格式（MUSCL）"""
    def minmod(a_val, b_val):
        """minmod限制器"""
        if a_val * b_val <= 0:
            return 0
        elif abs(a_val) < abs(b_val):
            return a_val
        else:
            return b_val
    
    unew = u.copy()
    
    # 扩展数组处理边界 (扩展2个点)
    u_ext = np.pad(u, (2, 2), mode='edge')
    
    # 计算界面通量 (N+1个界面)
    fluxes = np.zeros(len(u) + 1)
    
    # 对每个界面计算通量 (界面i-1/2)
    for i in range(len(u) + 1):
        # 在扩展数组中的索引 
        j = i + 2  # u_ext[j] 对应物理点i
        
        # 计算在点j-1, j, j+1, j+2处的斜率
        if j >= 2 and j < len(u_ext) - 2:
            # 计算左侧斜率 (在点j处)
            slope_left = minmod((u_ext[j] - u_ext[j-1]) / dx, (u_ext[j+1] - u_ext[j]) / dx)
            
            # 计算右侧斜率 (在点j+1处)
            slope_right = minmod((u_ext[j+1] - u_ext[j]) / dx, (u_ext[j+2] - u_ext[j+1]) / dx)
            
            # 重构界面j+1/2处的值
            u_minus = u_ext[j] + 0.5 * dx * slope_left    # 左侧重构值
            u_plus = u_ext[j+1] - 0.5 * dx * slope_right  # 右侧重构值
            
            # 迎风通量选择
            if a >= 0:
                # a > 0，使用左侧重构值
                fluxes[i] = a * u_minus
            else:
                # a < 0，使用右侧重构值
                fluxes[i] = a * u_plus
        else:
            # 边界处理，使用一阶迎风
            if a >= 0 and j > 0:
                fluxes[i] = a * u_ext[j]
            elif a < 0 and j < len(u_ext) - 1:
                fluxes[i] = a * u_ext[j]
            else:
                fluxes[i] = 0.0
    
    # 更新内部点（使用通量差分）
    for i in range(1, len(u) - 1):
        unew[i] = u[i] - dt / dx * (fluxes[i+1] - fluxes[i])
        
    return unew

# 重新实现MUSCL格式，更清晰的版本
def muscl_scheme_correct(u, dx, dt, a):
    """正确的MUSCL格式实现"""
    def minmod(a_val, b_val):
        """minmod限制器"""
        if a_val * b_val <= 0:
            return 0
        elif abs(a_val) <= abs(b_val):
            return a_val
        else:
            return b_val
    
    # 创建扩展数组
    u_ext = np.zeros(len(u) + 4)  # 扩展4个点
    u_ext[2:-2] = u  # 中间部分
    u_ext[0] = u[0]   # 左边界
    u_ext[1] = u[0]   # 左边界
    u_ext[-2] = u[-1] # 右边界
    u_ext[-1] = u[-1] # 右边界
    
    # 计算所有界面的重构值和通量
    fluxes = np.zeros(len(u) + 1)
    
    for i in range(len(u) + 1):
        # 界面i-1/2对应在扩展数组中的位置j+1/2
        j = i + 1  # u_ext[j] 对应原始数组的u[i-1]
        
        if 2 <= j <= len(u_ext) - 3:
            # 计算左侧点j的斜率
            delta_left = (u_ext[j] - u_ext[j-1]) / dx
            delta_right = (u_ext[j+1] - u_ext[j]) / dx
            slope_j = minmod(delta_left, delta_right)
            
            # 计算右侧点j+1的斜率
            delta_left_next = (u_ext[j+1] - u_ext[j]) / dx
            delta_right_next = (u_ext[j+2] - u_ext[j+1]) / dx
            slope_j1 = minmod(delta_left_next, delta_right_next)
            
            # 在界面j+1/2处重构值
            u_left = u_ext[j] + 0.5 * dx * slope_j      # 从左侧接近界面的值
            u_right = u_ext[j+1] - 0.5 * dx * slope_j1  # 从右侧接近界面的值
            
            # 迎风选择
            if a >= 0:
                fluxes[i] = a * u_left
            else:
                fluxes[i] = a * u_right
        else:
            # 边界处理
            if a >= 0 and j >= 1:
                fluxes[i] = a * u_ext[j]
            elif a < 0 and j < len(u_ext) - 1:
                fluxes[i] = a * u_ext[j+1]
            else:
                fluxes[i] = 0.0
    
    # 更新解
    unew = u.copy()
    for i in range(1, len(u) - 1):
        unew[i] = u[i] - dt / dx * (fluxes[i+1] - fluxes[i])
    
    return unew

# 主程序
def main():
    # 参数设置
    N = 150  # 网格数
    L = 1.0  # 计算域长度
    T = 1.0  # 总时间
    a = 0.2  # 波速

    dx = L / N
    cfl = 0.004  # CFL数设置为0.004
    dt = cfl * dx / abs(a)  # 根据CFL条件确定时间步长
    
    print(f"dx = {dx:.6f}, dt = {dt:.6f}, CFL = {a*dt/dx:.6f}")
    print(f"预计步数: {int(T/dt)}")

    # 初始化网格
    x = np.linspace(0, L, N + 1)
    u_initial = initial_condition(x)

    # 测试各种格式
    print("测试各格式...")
    try:
        test_upwind = upwind_scheme(u_initial, dx, min(dt, 0.1), a)
        test_muscl = muscl_scheme_correct(u_initial, dx, min(dt, 0.1), a)
        print("格式测试通过")
        print(f"初始解范围: [{np.min(u_initial):.3f}, {np.max(u_initial):.3f}]")
        print(f"迎风格式范围: [{np.min(test_upwind):.3f}, {np.max(test_upwind):.3f}]")
        print(f"MUSCL格式范围: [{np.min(test_muscl):.3f}, {np.max(test_muscl):.3f}]")
        print(f"迎风格式与初始差异: {np.linalg.norm(test_upwind - u_initial):.6f}")
        print(f"MUSCL格式与初始差异: {np.linalg.norm(test_muscl - u_initial):.6f}")
    except Exception as e:
        print(f"测试失败: {e}")

    # 1. 迎风格式
    u_upwind = u_initial.copy()
    t = 0.0
    step_count = 0
    while t < T:
        current_dt = min(dt, T - t)  # 确保最后一步精确到达T时刻
        u_upwind = upwind_scheme(u_upwind, dx, current_dt, a)
        t += current_dt
        step_count += 1
        if step_count % 50000 == 0:  # 减少输出频率
            print(f"Upwind step {step_count}, t = {t:.6f}")

    print(f"Upwind格式完成，总步数: {step_count}, 最终时间: {t:.6f}")

    # 2. Lax-Wendroff格式
    u_lax_wendroff = u_initial.copy()
    t = 0.0
    step_count = 0
    while t < T:
        current_dt = min(dt, T - t)
        u_lax_wendroff = lax_wendroff_scheme(u_lax_wendroff, dx, current_dt, a)
        t += current_dt
        step_count += 1
        if step_count % 50000 == 0:
            print(f"Lax-Wendroff step {step_count}, t = {t:.6f}")

    print(f"Lax-Wendroff格式完成，总步数: {step_count}, 最终时间: {t:.6f}")

    # 3. MUSCL TVD格式（二阶TVD）
    u_muscl = u_initial.copy()
    t = 0.0
    step_count = 0
    while t < T:
        current_dt = min(dt, T - t)
        u_muscl = muscl_scheme_correct(u_muscl, dx, current_dt, a)
        t += current_dt
        step_count += 1
        if step_count % 50000 == 0:
            print(f"MUSCL step {step_count}, t = {t:.6f}")

    print(f"MUSCL格式完成，总步数: {step_count}, 最终时间: {t:.6f}")

    # 4. WENO5 + RK3格式
    u_weno = u_initial.copy()
    t = 0.0
    step_count = 0
    while t < T:
        current_dt = min(dt, T - t)
        u_weno = rk3_step(u_weno, dx, current_dt, a)
        t += current_dt
        step_count += 1
        if step_count % 50000 == 0:
            print(f"WENO5 RK3 step {step_count}, t = {t:.6f}")

    print(f"WENO5格式完成，总步数: {step_count}, 最终时间: {t:.6f}")

    # 精确解 (在t=1.0时刻)
    u_exact = exact_solution(x, T, a)

    # 绘图 (2x2布局)
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.plot(x, u_initial, 'k--', label="Initial Condition", linewidth=1)
    plt.plot(x, u_upwind, 'o-', label="Upwind Scheme", markersize=3)
    plt.plot(x, u_exact, 'r-', label="Exact Solution (t=1.0)", linewidth=2)
    plt.legend()
    plt.title("1st Order Upwind Scheme")
    plt.xlabel("x")
    plt.ylabel("u(x, t)")
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(x, u_initial, 'k--', label="Initial Condition", linewidth=1)
    plt.plot(x, u_lax_wendroff, 's-', label="Lax-Wendroff Scheme", markersize=3)
    plt.plot(x, u_exact, 'r-', label="Exact Solution (t=1.0)", linewidth=2)
    plt.legend()
    plt.title("Lax-Wendroff Scheme")
    plt.xlabel("x")
    plt.ylabel("u(x, t)")
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.plot(x, u_initial, 'k--', label="Initial Condition", linewidth=1)
    plt.plot(x, u_muscl, '^-', label="MUSCL TVD Scheme", markersize=3)
    plt.plot(x, u_exact, 'r-', label="Exact Solution (t=1.0)", linewidth=2)
    plt.legend()
    plt.title("MUSCL TVD Scheme")
    plt.xlabel("x")
    plt.ylabel("u(x, t)")
    plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.plot(x, u_initial, 'k--', label="Initial Condition", linewidth=1)
    plt.plot(x, u_weno, 'd-', label="WENO5 + RK3", markersize=3)
    plt.plot(x, u_exact, 'r-', label="Exact Solution (t=1.0)", linewidth=2)
    plt.legend()
    plt.title("WENO5 + 3rd Order RK")
    plt.xlabel("x")
    plt.ylabel("u(x, t)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # 计算误差
    print("\nL2 Errors at t = 1.0:")
    error_upwind = np.sqrt(np.mean((u_upwind - u_exact)**2))
    error_lax = np.sqrt(np.mean((u_lax_wendroff - u_exact)**2))
    error_muscl = np.sqrt(np.mean((u_muscl - u_exact)**2))
    error_weno = np.sqrt(np.mean((u_weno - u_exact)**2))
    
    print(f"Upwind scheme: {error_upwind:.6f}")
    print(f"Lax-Wendroff scheme: {error_lax:.6f}")
    print(f"MUSCL TVD scheme: {error_muscl:.6f}")
    print(f"WENO5 + RK3 scheme: {error_weno:.6f}")
    
    # 显示解的范围
    print(f"\nSolution ranges at t = 1.0:")
    print(f"Upwind: [{np.min(u_upwind):.3f}, {np.max(u_upwind):.3f}]")
    print(f"Lax-Wendroff: [{np.min(u_lax_wendroff):.3f}, {np.max(u_lax_wendroff):.3f}]")
    print(f"MUSCL: [{np.min(u_muscl):.3f}, {np.max(u_muscl):.3f}]")
    print(f"WENO5: [{np.min(u_weno):.3f}, {np.max(u_weno):.3f}]")
    print(f"Exact: [{np.min(u_exact):.3f}, {np.max(u_exact):.3f}]")
    
    # 比较MUSCL和Upwind的差异
    diff_muscl_upwind = np.linalg.norm(u_muscl - u_upwind)
    print(f"\nMUSCL与Upwind解的差异: {diff_muscl_upwind:.6f}")

if __name__ == "__main__":
    main()