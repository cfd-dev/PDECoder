import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimSun']  # 或 ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import numpy as np
import matplotlib.pyplot as plt

# 参数设置
beta = 1.43e-3
T = 100.0
x_left, x_right = 0.0, 1.0

# 网格点数列表
N_list = [51, 101, 201]

# 存储结果
explicit_solutions = {}
implicit_solutions = {}

for N in N_list:
    # 空间离散
    h = (x_right - x_left) / (N - 1)
    x = np.linspace(x_left, x_right, N)

    # 显式格式的时间步长（稳定条件）
    k_explicit = h**2 / (2 * beta)  # 临界稳定
    num_steps_explicit = int(T / k_explicit) + 1
    k_explicit = T / num_steps_explicit  # 调整使刚好到T

    # 隐式格式：任意k，我们取相同k以方便比较
    k_implicit = k_explicit
    num_steps_implicit = num_steps_explicit

    print(f"\n=== 网格点数: {N}, h={h:.6f}, k={k_explicit:.6e} ===")

    # 初始化
    C_explicit = np.zeros(N)
    C_implicit = np.zeros(N)

    # 边界条件初始化
    C_explicit[0] = 100.0
    C_explicit[-1] = 0.0
    C_implicit[0] = 100.0
    C_implicit[-1] = 0.0

    # 显式格式求解
    r = beta * k_explicit / h**2
    for n in range(num_steps_explicit):
        C_new = np.copy(C_explicit)
        for i in range(1, N-1):
            C_new[i] = C_explicit[i] + r * (C_explicit[i+1] - 2*C_explicit[i] + C_explicit[i-1])
        C_explicit = C_new
        # 强制边界
        C_explicit[0] = 100.0
        C_explicit[-1] = 0.0

    explicit_solutions[N] = C_explicit.copy()

    # 隐式格式求解（后向欧拉）
    r_imp = beta * k_implicit / h**2
    # 构造三对角矩阵 A
    # 对于内部点 i=1..N-2: -r * C[i-1] + (1+2r)*C[i] - r * C[i+1] = C_old[i]
    # 边界已知，所以只需求解内部点

    # 内部点索引: 1 ~ N-2
    diag = np.ones(N-2) * (1 + 2*r_imp)
    subdiag = np.ones(N-3) * (-r_imp)
    superdiag = np.ones(N-3) * (-r_imp)

    # Thomas算法函数
    def thomas(a, b, c, d):
        n = len(d)
        cp = np.zeros(n-1)
        dp = np.zeros(n)
        x = np.zeros(n)

        cp[0] = c[0] / b[0]
        dp[0] = d[0] / b[0]

        for i in range(1, n-1):
            denom = b[i] - a[i-1] * cp[i-1]
            cp[i] = c[i] / denom
            dp[i] = (d[i] - a[i-1] * dp[i-1]) / denom

        dp[n-1] = (d[n-1] - a[n-2] * dp[n-2]) / (b[n-1] - a[n-2] * cp[n-2])

        x[n-1] = dp[n-1]
        for i in range(n-2, -1, -1):
            x[i] = dp[i] - cp[i] * x[i+1]

        return x

    C_current = np.zeros(N)
    C_current[0] = 100.0
    C_current[-1] = 0.0
    C_old = C_current.copy()

    for n in range(num_steps_implicit):
        # 右端项：C_old[1:N-1]
        rhs = C_old[1:N-1].copy()
        # 边界贡献：左侧边界影响第一个内部点，右侧影响最后一个
        rhs[0] += r_imp * 100.0   # C[0] = 100
        rhs[-1] += r_imp * 0.0    # C[N-1] = 0

        # 求解内部点
        internal_sol = thomas(subdiag, diag, superdiag, rhs)
        C_current[1:N-1] = internal_sol
        C_current[0] = 100.0
        C_current[-1] = 0.0

        C_old = C_current.copy()

    implicit_solutions[N] = C_current.copy()

    # 输出最后时刻解
    print(f"显式格式在 t=100 的解（前5点）: {C_explicit[:5]}")
    print(f"隐式格式在 t=100 的解（前5点）: {C_current[:5]}")

# ========================
# 7. 绘图比较
# ========================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for N in N_list:
    plt.plot(np.linspace(0,1,N), explicit_solutions[N], label=f'Explicit N={N}', marker='o', markersize=3)
plt.title('Explicit Format')
plt.xlabel('x')
plt.ylabel('C(t=100, x)')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
for N in N_list:
    plt.plot(np.linspace(0,1,N), implicit_solutions[N], label=f'Implicit N={N}', marker='s', markersize=3)
plt.title('Implicit Format')
plt.xlabel('x')
plt.ylabel('C(t=100, x)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ========================
# 8. Richardson外推法分析隐式格式精度
# ========================

print("\n=== Richardson 外推法分析隐式格式收敛阶 ===")

# 选取最细网格作为参考（201点）
ref_N = 201
ref_x = np.linspace(0,1,ref_N)
ref_solution = implicit_solutions[ref_N]

# 插值到统一网格（为了误差计算）
def interpolate_to_ref(x_fine, sol_fine, x_coarse):
    from scipy.interpolate import interp1d
    f = interp1d(x_coarse, sol_fine, kind='linear', fill_value="extrapolate")
    return f(x_fine)

# 计算不同网格相对于ref的L2误差
errors = {}
for N in N_list:
    if N == ref_N:
        continue
    x_coarse = np.linspace(0,1,N)
    sol_coarse = implicit_solutions[N]
    sol_interp = interpolate_to_ref(ref_x, sol_coarse, x_coarse)
    error = np.linalg.norm(sol_interp - ref_solution, ord=2) / np.sqrt(len(ref_x))
    errors[N] = error

# 计算收敛阶
sorted_N = sorted(errors.keys())
for i in range(len(sorted_N)-1):
    N1 = sorted_N[i]
    N2 = sorted_N[i+1]
    h1 = 1.0 / (N1 - 1)
    h2 = 1.0 / (N2 - 1)
    err1 = errors[N1]
    err2 = errors[N2]
    p = np.log(err1 / err2) / np.log(h1 / h2)
    print(f"从 N={N1} 到 N={N2}: 收敛阶 p ≈ {p:.4f}")

# 可选：绘制误差随h变化图
h_vals = [1.0/(N-1) for N in sorted_N]
err_vals = [errors[N] for N in sorted_N]

plt.figure()
plt.loglog(h_vals, err_vals, 'o-', label='隐式格式 L2误差')
plt.xlabel('h')
plt.ylabel('L2 Error')
plt.title('隐式格式收敛性分析')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.show()