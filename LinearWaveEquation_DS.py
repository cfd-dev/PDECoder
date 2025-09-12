import numpy as np
import matplotlib.pyplot as plt

# 参数设置
a = 0.2  # 波速
L = 1.0  # 计算域长度
N = 100  # 网格数
dx = L / N  # 空间步长
CFL = 0.004  # CFL数
dt = CFL * dx / abs(a)  # 时间步长
T = 1.0  # 总时间
nt = int(T / dt)  # 时间步数
print(f"时间步数: {nt}, 时间步长: {dt:.6f}")

# 网格点 (包括左右各3个虚拟点用于边界处理)
x = np.linspace(-3*dx, L+3*dx, N+7)  # 包括虚拟边界点
x_main = x[3:-3]  # 主计算域

# 初始条件函数
def initial_condition(x):
    u = np.zeros_like(x)
    for i in range(len(x)):
        # 将x映射到[0,1]周期域内
        x_mapped = x[i] % L
        if x_mapped <= 0.2:
            u[i] = 0.0
        elif 0.2 < x_mapped <= 0.5:
            u[i] = np.sin((x_mapped - 0.2) * 10 * np.pi)
        elif 0.5 < x_mapped <= 0.7:
            u[i] = 7.5 * (x_mapped - 0.5)
        else:
            u[i] = -1.0
    return u

# 精确解（考虑周期边界）
def exact_solution(x, t):
    # 将x-at映射到[0,1]周期域内
    x_shifted = (x - a * t) % L
    return initial_condition(x_shifted)

# 周期边界条件处理
def apply_periodic_bc(u):
    # 左边界虚拟点
    u[0] = u[-7]
    u[1] = u[-6]
    u[2] = u[-5]
    
    # 右边界虚拟点
    u[-1] = u[6]
    u[-2] = u[5]
    u[-3] = u[4]
    
    return u

# 一阶迎风格式
def upwind_1st_order(u, dt, dx, a):
    u_new = np.zeros_like(u)
    nu = a * dt / dx
    
    # 内部点更新
    for i in range(3, len(u)-3):
        if a > 0:
            u_new[i] = u[i] - nu * (u[i] - u[i-1])
        else:
            u_new[i] = u[i] - nu * (u[i+1] - u[i])
    
    # 应用周期边界条件
    u_new = apply_periodic_bc(u_new)
    
    return u_new

# 二阶迎风格式 (Beam-Warming)
def upwind_2nd_order(u, dt, dx, a):
    u_new = np.zeros_like(u)
    nu = a * dt / dx
    
    # 内部点更新
    for i in range(3, len(u)-3):
        if a > 0:
            u_new[i] = u[i] - nu * (3*u[i] - 4*u[i-1] + u[i-2])/2
        else:
            u_new[i] = u[i] - nu * (-3*u[i] + 4*u[i+1] - u[i+2])/2
    
    # 应用周期边界条件
    u_new = apply_periodic_bc(u_new)
    
    return u_new

# Lax-Wendroff格式（修正版）
def lax_wendroff(u, dt, dx, a):
    u_new = np.zeros_like(u)
    nu = a * dt / dx
    
    # 内部点更新
    for i in range(3, len(u)-3):
        u_new[i] = u[i] - nu/2 * (u[i+1] - u[i-1]) + nu**2/2 * (u[i+1] - 2*u[i] + u[i-1])
    
    # 应用周期边界条件
    u_new = apply_periodic_bc(u_new)
    
    return u_new

# TVD格式 (带有minmod限制器的Lax-Wendroff)
def tvd_lax_wendroff(u, dt, dx, a):
    u_new = np.zeros_like(u)
    nu = a * dt / dx
    
    # Minmod限制器函数
    def minmod(a, b):
        if a * b <= 0:
            return 0.0
        else:
            return np.sign(a) * min(abs(a), abs(b))
    
    # 内部点更新
    for i in range(3, len(u)-3):
        # 计算斜率
        if a > 0:
            r = (u[i] - u[i-1]) / (u[i+1] - u[i] + 1e-10)
            phi = minmod(1, r)  # minmod限制器
            u_new[i] = u[i] - nu * (u[i] - u[i-1]) - 0.5 * nu * (1 - nu) * phi * (u[i+1] - 2*u[i] + u[i-1])
        else:
            r = (u[i+1] - u[i]) / (u[i] - u[i-1] + 1e-10)
            phi = minmod(1, r)  # minmod限制器
            u_new[i] = u[i] - nu * (u[i+1] - u[i]) - 0.5 * nu * (1 + nu) * phi * (u[i+1] - 2*u[i] + u[i-1])
    
    # 应用周期边界条件
    u_new = apply_periodic_bc(u_new)
    
    return u_new

# WENO5重构函数
def weno5_reconstruct(u, direction):
    epsilon = 1e-6
    u_recon = np.zeros_like(u)
    
    if direction == 'left':
        for i in range(3, len(u)-3):
            # 三个候选模板
            v1 = (2*u[i-3] - 7*u[i-2] + 11*u[i-1]) / 6
            v2 = (-u[i-2] + 5*u[i-1] + 2*u[i]) / 6
            v3 = (2*u[i-1] + 5*u[i] - u[i+1]) / 6
            
            # 计算光滑度指标
            IS1 = 13/12*(u[i-3] - 2*u[i-2] + u[i-1])**2 + 1/4*(u[i-3] - 4*u[i-2] + 3*u[i-1])**2
            IS2 = 13/12*(u[i-2] - 2*u[i-1] + u[i])**2 + 1/4*(u[i-2] - u[i])**2
            IS3 = 13/12*(u[i-1] - 2*u[i] + u[i+1])**2 + 1/4*(3*u[i-1] - 4*u[i] + u[i+1])**2
            
            # 计算权重
            alpha1 = 0.1 / (IS1 + epsilon)**2
            alpha2 = 0.6 / (IS2 + epsilon)**2
            alpha3 = 0.3 / (IS3 + epsilon)**2
            alpha_sum = alpha1 + alpha2 + alpha3
            
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            w3 = alpha3 / alpha_sum
            
            # 加权平均
            u_recon[i] = w1*v1 + w2*v2 + w3*v3
    
    return u_recon

# WENO5格式的空间离散（返回RHS）
def weno5_rhs(u, dx, a):
    rhs = np.zeros_like(u)
    
    # 重构左界面值
    u_left = weno5_reconstruct(u, 'left')
    
    # 计算通量
    f = a * u_left
    
    # 计算RHS
    for i in range(3, len(u)-3):
        rhs[i] = - (f[i+1] - f[i]) / dx
    
    return rhs

# 三阶Runge-Kutta时间积分（修正版）
def runge_kutta_3rd(u, dt, dx, a, spatial_rhs):
    # 第一步
    k1 = spatial_rhs(u, dx, a)
    u1 = u + dt * k1
    u1 = apply_periodic_bc(u1)
    
    # 第二步
    k2 = spatial_rhs(u1, dx, a)
    u2 = 3/4 * u + 1/4 * u1 + 1/4 * dt * k2
    u2 = apply_periodic_bc(u2)
    
    # 第三步
    k3 = spatial_rhs(u2, dx, a)
    u_new = 1/3 * u + 2/3 * u2 + 2/3 * dt * k3
    u_new = apply_periodic_bc(u_new)
    
    return u_new

# 初始化
u0 = initial_condition(x)
u_exact = exact_solution(x_main, T)

# 数值求解
u_upwind1 = u0.copy()
u_upwind2 = u0.copy()
u_lax_wendroff = u0.copy()
u_tvd = u0.copy()
u_weno = u0.copy()

# 时间推进
for n in range(nt):
    # 一阶迎风
    u_upwind1 = upwind_1st_order(u_upwind1, dt, dx, a)
    
    # 二阶迎风
    u_upwind2 = upwind_2nd_order(u_upwind2, dt, dx, a)
    
    # Lax-Wendroff
    u_lax_wendroff = lax_wendroff(u_lax_wendroff, dt, dx, a)
    
    # TVD
    u_tvd = tvd_lax_wendroff(u_tvd, dt, dx, a)
    
    # WENO5 with Runge-Kutta
    u_weno = runge_kutta_3rd(u_weno, dt, dx, a, weno5_rhs)

# 提取主计算域的结果
u_upwind1_main = u_upwind1[3:-3]
u_upwind2_main = u_upwind2[3:-3]
u_lax_wendroff_main = u_lax_wendroff[3:-3]
u_tvd_main = u_tvd[3:-3]
u_weno_main = u_weno[3:-3]

# 绘图比较
plt.figure(figsize=(12, 8))
plt.plot(x_main, u_exact, 'k-', linewidth=2, label='Exact')
plt.plot(x_main, u_upwind1_main, 'b--', linewidth=1.5, label='1st Order Upwind')
plt.plot(x_main, u_upwind2_main, 'g--', linewidth=1.5, label='2nd Order Upwind')
plt.plot(x_main, u_lax_wendroff_main, 'r--', linewidth=1.5, label='Lax-Wendroff')
plt.plot(x_main, u_tvd_main, 'm--', linewidth=1.5, label='TVD (Minmod)')
plt.plot(x_main, u_weno_main, 'c--', linewidth=1.5, label='WENO5 + RK3')

plt.xlabel('x')
plt.ylabel('u')
plt.title('Comparison of Numerical Schemes for 1D Hyperbolic Equation\n(CFL=0.004, N=100, t=1.0)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(-1.5, 1.5)
plt.tight_layout()
plt.show()

# 计算误差
def l2_error(u_num, u_exact):
    return np.sqrt(np.sum((u_num - u_exact)**2) / len(u_num))

errors = {
    '1st Order Upwind': l2_error(u_upwind1_main, u_exact),
    '2nd Order Upwind': l2_error(u_upwind2_main, u_exact),
    'Lax-Wendroff': l2_error(u_lax_wendroff_main, u_exact),
    'TVD': l2_error(u_tvd_main, u_exact),
    'WENO5+RK3': l2_error(u_weno_main, u_exact)
}

print("L2 Errors:")
for scheme, error in errors.items():
    print(f"{scheme}: {error:.6f}")