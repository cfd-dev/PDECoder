import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 参数设置
beta = 1.43e-3
T = 100.0
L = 1.0

# 网格点数列表
N_list = [51, 101, 201]
h_list = [(L)/(n-1) for n in N_list]

# 时间步长选择：保证显式稳定（r <= 0.5）
h_min = h_list[-1]  # 最小h
r_max = 0.5
tau = r_max * h_min**2 / beta
M = int(T / tau)
print(f"时间步长 τ = {tau:.6f}, 总步数 M = {M}")

# 初始化存储结果
explicit_solutions = []
implicit_solutions = []

for N in N_list:
    h = L / (N - 1)
    x = np.linspace(0, L, N)
    
    # 初始条件
    C = np.zeros(N)
    C[0] = 100.0  # 左边界
    C[-1] = 0.0   # 右边界
    
    # 显式格式
    C_exp = C.copy()
    r = beta * tau / h**2
    print(f"N={N}, h={h:.6f}, r={r:.6f}")
    
    for n in range(M):
        C_new = C_exp.copy()
        for i in range(1, N-1):
            C_new[i] = C_exp[i] + r * (C_exp[i+1] - 2*C_exp[i] + C_exp[i-1])
        C_new[0] = 100.0
        C_new[-1] = 0.0
        C_exp = C_new
    
    explicit_solutions.append(C_exp.copy())
    
    # 隐式格式 (Crank-Nicolson)
    C_imp = C.copy()
    r = beta * tau / h**2
    
    # 构造系数矩阵（三对角）
    A = np.zeros((N, N))
    b = np.zeros(N)
    
    # 边界
    A[0, 0] = 1.0
    b[0] = 100.0
    A[-1, -1] = 1.0
    b[-1] = 0.0
    
    # 内部点
    for i in range(1, N-1):
        A[i, i-1] = -r
        A[i, i] = 2 + 2*r
        A[i, i+1] = -r
    
    for n in range(M):
        for i in range(1, N-1):
            b[i] = r * C_imp[i-1] + (2 - 2*r) * C_imp[i] + r * C_imp[i+1]
        C_imp = np.linalg.solve(A, b)
    
    implicit_solutions.append(C_imp.copy())

# 绘图比较
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for i, N in enumerate(N_list):
    plt.plot(np.linspace(0,1,N), explicit_solutions[i], label=f'显式格式 N={N}')
plt.title('显式格式解')
plt.xlabel('x')
plt.ylabel('C(x, t=100)')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
for i, N in enumerate(N_list):
    plt.plot(np.linspace(0,1,N), implicit_solutions[i], label=f'隐式格式 N={N}')
plt.title('隐式格式解 (Crank-Nicolson)')
plt.xlabel('x')
plt.ylabel('C(x, t=100)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Richardson 外推分析（针对隐式格式）
def get_value_at_x_half(sol, x_grid):
    idx = np.argmin(np.abs(x_grid - 0.5))
    return sol[idx]

values_implicit = [get_value_at_x_half(sol, np.linspace(0,1,N)) for sol, N in zip(implicit_solutions, N_list)]
values_explicit = [get_value_at_x_half(sol, np.linspace(0,1,N)) for sol, N in zip(explicit_solutions, N_list)]

print("\n--- Richardson 外推分析 ---")
print("N=51, 101, 201 在 x=0.5 处的值:")

print("显式格式:")
for i, N in enumerate(N_list):
    print(f"N={N}: C(0.5) = {values_explicit[i]:.6f}")

print("隐式格式:")
for i, N in enumerate(N_list):
    print(f"N={N}: C(0.5) = {values_implicit[i]:.6f}")

# 估算收敛阶（显式格式 vs 隐式格式）
print("\n--- 收敛阶估计 ---")

# 使用 N=201 的解作为参考解
ref_exp = values_explicit[-1]
ref_imp = values_implicit[-1]

# 显式格式误差
err_exp_51 = abs(values_explicit[0] - ref_exp)
err_exp_101 = abs(values_explicit[1] - ref_exp)

# 隐式格式误差
err_imp_51 = abs(values_implicit[0] - ref_imp)
err_imp_101 = abs(values_implicit[1] - ref_imp)

h1 = h_list[0]  # N=51
h2 = h_list[1]  # N=101

# 显式格式收敛阶
p_exp = np.log2(err_exp_51 / err_exp_101) / np.log2(h1 / h2)
print(f"显式格式收敛阶 p ≈ {p_exp:.3f}")

# 隐式格式收敛阶
p_imp = np.log2(err_imp_51 / err_imp_101) / np.log2(h1 / h2)
print(f"隐式格式收敛阶 p ≈ {p_imp:.3f}")

# Richardson 外推（仅针对隐式格式）
u_ref1 = (4 * values_implicit[1] - values_implicit[0]) / 3
print(f"第一次外推 (N=51 & 101): C(0.5) ≈ {u_ref1:.6f}")

u_ref2 = (4 * values_implicit[2] - values_implicit[1]) / 3
print(f"第二次外推 (N=101 & 201): C(0.5) ≈ {u_ref2:.6f}")