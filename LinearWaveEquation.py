import numpy as np
import matplotlib.pyplot as plt

# 参数设置
N = 100  # 网格数
L = 1.0  # 计算域长度
T = 1.0  # 计算时间
a = 0.2  # 波速
CFL = 0.004  # CFL 数
dx = L / N  # 空间步长
dt = CFL * dx / a  # 时间步长
nt = int(T / dt)  # 时间步数

print(f"时间步数: {nt}, 时间步长: {dt}")

# 空间网格
x = np.linspace(0, L, N+1)

# 初值条件
def initial_condition(x):
    u = np.zeros_like(x)
    u[x <= 0.2] = 0.0
    u[(x > 0.2) & (x <= 0.5)] = np.sin((x[(x > 0.2) & (x <= 0.5)] - 0.2) * 10 * np.pi)
    u[(x > 0.5) & (x <= 0.7)] = 7.5 * (x[(x > 0.5) & (x <= 0.7)] - 0.5)
    u[x > 0.7] = -1.0
    return u

# 精确解
def exact_solution(x, t):
    x_shifted = x - a * t
    # 处理周期性边界条件
    x_shifted = x_shifted % L
    return initial_condition(x_shifted)

# 一阶迎风格式
def first_order_upwind(u, dt, dx, a):
    unew = u.copy()
    for i in range(1, N):
        unew[i] = u[i] - a * dt / dx * (u[i] - u[i-1])
    # 边界条件（周期性）
    unew[0] = unew[N-1]
    unew[N] = unew[1]
    return unew

# 二阶迎风格式
def second_order_upwind(u, dt, dx, a):
    unew = u.copy()
    for i in range(2, N):
        unew[i] = u[i] - a * dt / (2 * dx) * (3 * u[i] - 4 * u[i-1] + u[i-2])
    # 边界条件
    unew[0] = unew[N-2]
    unew[1] = unew[N-1]
    unew[N] = unew[2]
    unew[N-1] = unew[1]
    return unew

# Lax-Wendroff 格式
def lax_wendroff(u, dt, dx, a):
    unew = u.copy()
    for i in range(1, N):
        unew[i] = u[i] - 0.5 * a * dt / dx * (u[i+1] - u[i-1]) \
                  + 0.5 * (a * dt / dx)**2 * (u[i+1] - 2 * u[i] + u[i-1])
    # 边界条件
    unew[0] = unew[N-1]
    unew[N] = unew[1]
    return unew

# 错误的TVD-Lax-Wendroff 格式（使用 MinMod 通量限制器）
# def tvd_lax_wendroff(u, dt, dx, a):
#     unew = u.copy()
#     for i in range(1, N):
#         if i > 0 and i < N:
#             dplus = (u[i+1] - u[i]) / dx if i < N-1 else (u[i] - u[i-1]) / dx
#             dminus = (u[i] - u[i-1]) / dx if i > 0 else (u[i+1] - u[i]) / dx
#             phi = minmod(dplus, dminus)
#         else:
#             phi = 0
#         unew[i] = u[i] - 0.5 * a * dt / dx * (u[i+1] - u[i-1]) \
#                   + 0.5 * (a * dt / dx)**2 * (u[i+1] - 2 * u[i] + u[i-1]) \
#                   - 0.5 * a * dt * phi
#     # 边界条件
#     unew[0] = unew[N-1]
#     unew[N] = unew[1]
#     return unew

# 正确的TVD-Lax-Wendroff格式
def tvd_lax_wendroff(u, dt, dx, a):
    unew = u.copy()
    sigma = a * dt / dx  # CFL数
    
    # 计算sigma1, sigma2, sigma3
    sigma1 = (sigma + abs(sigma)) / 2.0
    sigma2 = (sigma - abs(sigma)) / 2.0
    sigma3 = 0.5 * abs(sigma) * (1.0 - abs(sigma))
    
    # 避免除以零的小量
    SMALL = 1e-10
    
    for i in range(1, N):
        # 计算差分
        dum1 = u[i] - u[i-1] + SMALL
        # 处理边界情况
        dum2 = u[i-1] - u[i-2] + SMALL if i >= 2 else dum1
        dup1 = u[i+1] - u[i] + SMALL
        dup2 = u[i+2] - u[i+1] + SMALL if i < N-1 else dup1
        
        # 计算梯度比
        if a > 0:  # 波向右传播
            ita_p1 = dum1 / dup1
            ita_m1 = dum2 / dum1 if i >= 2 else ita_p1
        else:  # 波向左传播
            ita_p1 = dup2 / dup1 if i < N-1 else 1.0
            ita_m1 = dup1 / dum1
        
        # 应用MinMod限制器
        fai_p1 = minmod(ita_p1, 1.0)
        fai_m1 = minmod(ita_m1, 1.0)
        
        # 时间推进公式
        unew[i] = u[i] - sigma1 * dum1 - sigma2 * dup1 - sigma3 * (fai_p1 * dup1 - fai_m1 * dum1)
    
    # 处理边界条件（周期性）
    unew[0] = unew[N-1]
    unew[N] = unew[1]
    
    return unew

def minmod(a, b):
    if a * b > 0:
        return np.sign(a) * min(abs(a), abs(b))
    else:
        return 0

# ==================== WENO5 格式完整实现 ====================

def weno5_reconstruction(u):
    """
    WENO5重构，返回界面左右两侧的值
    """
    # 扩展数组以处理边界条件
    n = len(u)
    u_ext = np.zeros(n + 6)
    
    # 填充内部值
    u_ext[3:-3] = u
    
    # 周期性边界条件
    u_ext[0] = u[-3]
    u_ext[1] = u[-2]
    u_ext[2] = u[-1]
    u_ext[-3] = u[0]
    u_ext[-2] = u[1]
    u_ext[-1] = u[2]
    
    fl = np.zeros(n)  # 左侧重构值
    fr = np.zeros(n)  # 右侧重构值
    
    # WENO权重参数
    epsilon = 1e-6
    
    # 对每个内部点进行WENO5重构
    for i in range(n):
        # 计算i+1/2界面的左侧重构值
        j = i + 3  # 在扩展数组中的位置
        
        if j >= 2 and j <= len(u_ext) - 3:
            # 三个候选模板的重构值
            v1 = (1/3) * u_ext[j-2] - (7/6) * u_ext[j-1] + (11/6) * u_ext[j]
            v2 = (-1/6) * u_ext[j-1] + (5/6) * u_ext[j] + (1/3) * u_ext[j+1]
            v3 = (1/3) * u_ext[j] + (5/6) * u_ext[j+1] - (1/6) * u_ext[j+2]
            
            # 光滑指示子
            IS1 = (13/12) * (u_ext[j-2] - 2*u_ext[j-1] + u_ext[j])**2 + \
                  (1/4) * (u_ext[j-2] - 4*u_ext[j-1] + 3*u_ext[j])**2
            IS2 = (13/12) * (u_ext[j-1] - 2*u_ext[j] + u_ext[j+1])**2 + \
                  (1/4) * (u_ext[j-1] - u_ext[j+1])**2
            IS3 = (13/12) * (u_ext[j] - 2*u_ext[j+1] + u_ext[j+2])**2 + \
                  (1/4) * (3*u_ext[j] - 4*u_ext[j+1] + u_ext[j+2])**2
            
            # WENO权重
            alpha1 = 1 / (IS1 + epsilon)**2
            alpha2 = 6 / (IS2 + epsilon)**2
            alpha3 = 3 / (IS3 + epsilon)**2
            omega1 = alpha1 / (alpha1 + alpha2 + alpha3)
            omega2 = alpha2 / (alpha1 + alpha2 + alpha3)
            omega3 = alpha3 / (alpha1 + alpha2 + alpha3)
            
            fl[i] = omega1 * v1 + omega2 * v2 + omega3 * v3
        
        # 计算i-1/2界面的右侧重构值（用于通量计算）
        if j >= 3 and j <= len(u_ext) - 2:
            v1_r = (1/3) * u_ext[j-3] - (7/6) * u_ext[j-2] + (11/6) * u_ext[j-1]
            v2_r = (-1/6) * u_ext[j-2] + (5/6) * u_ext[j-1] + (1/3) * u_ext[j]
            v3_r = (1/3) * u_ext[j-1] + (5/6) * u_ext[j] - (1/6) * u_ext[j+1]
            
            # 光滑指示子（右侧）
            IS1_r = (13/12) * (u_ext[j-3] - 2*u_ext[j-2] + u_ext[j-1])**2 + \
                    (1/4) * (u_ext[j-3] - 4*u_ext[j-2] + 3*u_ext[j-1])**2
            IS2_r = (13/12) * (u_ext[j-2] - 2*u_ext[j-1] + u_ext[j])**2 + \
                    (1/4) * (u_ext[j-2] - u_ext[j])**2
            IS3_r = (13/12) * (u_ext[j-1] - 2*u_ext[j] + u_ext[j+1])**2 + \
                    (1/4) * (3*u_ext[j-1] - 4*u_ext[j] + u_ext[j+1])**2
            
            # WENO权重（右侧）
            alpha1_r = 1 / (IS1_r + epsilon)**2
            alpha2_r = 6 / (IS2_r + epsilon)**2
            alpha3_r = 3 / (IS3_r + epsilon)**2
            omega1_r = alpha1_r / (alpha1_r + alpha2_r + alpha3_r)
            omega2_r = alpha2_r / (alpha1_r + alpha2_r + alpha3_r)
            omega3_r = alpha3_r / (alpha1_r + alpha2_r + alpha3_r)
            
            fr[i] = omega1_r * v1_r + omega2_r * v2_r + omega3_r * v3_r
    
    return fl, fr

# WENO5数值通量
def weno5_flux(u, a):
    """
    计算WENO5数值通量
    """
    fl, fr = weno5_reconstruction(u)
    
    # 对于线性方程u_t + a*u_x = 0，通量f = a*u
    # 使用迎风数值通量
    flux = np.zeros(len(u) + 1)
    
    for i in range(len(u)):
        if a >= 0:
            if i < len(fl):
                flux[i] = a * fl[i]  # 使用左侧重构值
        else:
            if i < len(fr):
                flux[i] = a * fr[i]  # 使用右侧重构值
    
    return flux

# 三阶Runge-Kutta时间积分
def rk3_step(u, dt, dx, a):
    """
    使用三阶Runge-Kutta方法进行时间积分
    """
    # 确保u的长度正确
    n = len(u)
    
    # 第一步
    flux1 = weno5_flux(u, a)
    flux1 = flux1[:n]  # 确保长度匹配
    u1 = u.copy()
    for i in range(1, n-1):
        u1[i] = u[i] - dt / dx * (flux1[i] - flux1[i-1])
    
    # 边界条件
    u1[0] = u1[n-2]
    u1[n-1] = u1[1]
    
    # 第二步
    flux2 = weno5_flux(u1, a)
    flux2 = flux2[:n]  # 确保长度匹配
    u2 = (3/4) * u + (1/4) * u1
    for i in range(1, n-1):
        u2[i] = u2[i] - (1/4) * dt / dx * (flux2[i] - flux2[i-1])
    
    # 边界条件
    u2[0] = u2[n-2]
    u2[n-1] = u2[1]
    
    # 第三步
    flux3 = weno5_flux(u2, a)
    flux3 = flux3[:n]  # 确保长度匹配
    u3 = (1/3) * u + (2/3) * u2
    for i in range(1, n-1):
        u3[i] = u3[i] - (2/3) * dt / dx * (flux3[i] - flux3[i-1])
    
    # 边界条件
    u3[0] = u3[n-2]
    u3[n-1] = u3[1]
    
    return u3

# WENO5主程序
def weno5_solver(u0, dt, dx, a, nt):
    """
    WENO5格式求解线性传输方程
    """
    u = u0.copy()
    
    for n in range(nt):
        u = rk3_step(u, dt, dx, a)
        
        # 每1000步打印进度
        if n % 1000 == 0:
            print(f"WENO5 progress: {n}/{nt} steps")
    
    return u

# ==================== 主程序 ====================

# 初始化
u_exact = exact_solution(x, T)
u_first_order = initial_condition(x)
u_second_order = initial_condition(x)
u_lax_wendroff = initial_condition(x)
u_tvd_lax_wendroff = initial_condition(x)
u_weno5 = initial_condition(x)

# 时间推进
for n in range(nt):
    u_first_order = first_order_upwind(u_first_order, dt, dx, a)
    u_second_order = second_order_upwind(u_second_order, dt, dx, a)
    u_lax_wendroff = lax_wendroff(u_lax_wendroff, dt, dx, a)
    u_tvd_lax_wendroff = tvd_lax_wendroff(u_tvd_lax_wendroff, dt, dx, a)
    u_weno5 = rk3_step(u_weno5, dt, dx, a)
    
    # 每1000步打印进度
    if n % 1000 == 0:
        print(f"Progress: {n}/{nt} steps")

# 绘图
plt.figure(figsize=(15, 10))
plt.plot(x, u_exact, 'k-', label='Exact Solution', linewidth=3)
plt.plot(x, u_first_order, 'r--', label='First Order Upwind', linewidth=2)
plt.plot(x, u_second_order, 'b-.', label='Second Order Upwind', linewidth=2)
plt.plot(x, u_lax_wendroff, 'g:', label='Lax-Wendroff', linewidth=2)
plt.plot(x, u_tvd_lax_wendroff, 'm-', label='TVD Lax-Wendroff', linewidth=2)
plt.plot(x, u_weno5, 'c-', label='WENO5', linewidth=2)

plt.xlabel('x', fontsize=14)
plt.ylabel('u(x)', fontsize=14)
plt.title(f'Comparison of Numerical Solutions at t={T}s (N={N}, CFL={CFL})', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(-1.5, 2.5)
plt.tight_layout()
plt.show()

# 输出误差分析
def compute_error(u_num, u_exact):
    """计算L2误差"""
    return np.sqrt(np.sum((u_num - u_exact)**2) * dx)

print("\n=== 误差分析 ===")
print(f"First Order Upwind L2 Error: {compute_error(u_first_order, u_exact):.6f}")
print(f"Second Order Upwind L2 Error: {compute_error(u_second_order, u_exact):.6f}")
print(f"Lax-Wendroff L2 Error: {compute_error(u_lax_wendroff, u_exact):.6f}")
print(f"TVD Lax-Wendroff L2 Error: {compute_error(u_tvd_lax_wendroff, u_exact):.6f}")
print(f"WENO5 L2 Error: {compute_error(u_weno5, u_exact):.6f}")

# 单独绘制WENO5结果以更好地观察
plt.figure(figsize=(12, 6))
plt.plot(x, u_exact, 'k-', label='Exact Solution', linewidth=3)
plt.plot(x, u_weno5, 'c-', label='WENO5', linewidth=2)
plt.xlabel('x')
plt.ylabel('u(x)')
plt.title('WENO5 vs Exact Solution')
plt.legend()
plt.grid(True)
plt.show()