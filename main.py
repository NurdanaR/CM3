import math

# =========================
# OUTPUT SECTION (INPUT)
# =========================
x = list(map(float, input("Enter x values: ").split()))
y = list(map(float, input("Enter y values: ").split()))
n = len(x)

# =========================
# COMMON SUMS
# =========================
sx = sy = sx2 = sxy = 0
for i in range(n):
    sx += x[i]
    sy += y[i]
    sx2 += x[i]**2
    sxy += x[i]*y[i]

# ==================================================
# 1) Linear model: ŷ = A x + B
# ==================================================
A1 = (n*sxy - sx*sy) / (n*sx2 - sx**2)
B1 = (sy - A1*sx) / n

SSE1 = R1 = 0
for i in range(n):
    y_hat = A1*x[i] + B1
    E = y[i] - y_hat
    SSE1 += E**2
    R1 += y[i]**2 - y_hat**2
R1 = math.sqrt(abs(R1))

print("\nLinear model (Least Squares)")
print(f"ŷ = {B1:.4f} + {A1:.4f}x")
print("E = y − ŷ")
print(f"SSE = Σ(E²) = {SSE1:.6f}")
print(f"R = √(Σ(y² − ŷ²)) = {R1:.6f}")

# ==================================================
# 2) Quadratic model: y = a x² + b x + c
# ==================================================
sx3 = sx4 = sx2y = 0
for i in range(n):
    sx3 += x[i]**3
    sx4 += x[i]**4
    sx2y += x[i]**2 * y[i]

D = (
    n*(sx2*sx4 - sx3**2)
    - sx*(sx*sx4 - sx2*sx3)
    + sx2*(sx*sx3 - sx2**2)
)

Da = (
    sy*(sx2*sx4 - sx3**2)
    - sx*(sxy*sx4 - sx3*sx2y)
    + sx2*(sxy*sx3 - sx2*sx2y)
)

Db = (
    n*(sxy*sx4 - sx3*sx2y)
    - sy*(sx*sx4 - sx2*sx3)
    + sx2*(sx*sx2y - sxy*sx2)
)

Dc = (
    n*(sx2*sx2y - sxy*sx3)
    - sx*(sx*sx2y - sxy*sx2)
    + sy*(sx*sx3 - sx2**2)
)

a2 = Da / D
b2 = Db / D
c2 = Dc / D

SSE2 = R2 = 0
for i in range(n):
    y_hat = a2*x[i]**2 + b2*x[i] + c2
    E = y[i] - y_hat
    SSE2 += E**2
    R2 += y[i]**2 - y_hat**2
R2 = math.sqrt(abs(R2))

print("\nQuadratic model (Least Squares)")
print(f"y = {a2:.4f}x² + {b2:.4f}x + {c2:.4f}")
print("E = y − ŷ")
print(f"SSE = Σ(E²) = {SSE2:.6f}")
print(f"R = √(Σ(y² − ŷ²)) = {R2:.6f}")

# ==================================================
# 3) Power model: y = a^(b x)
# ==================================================
syL = sxyL = 0
for i in range(n):
    syL += math.log(y[i])
    sxyL += x[i]*math.log(y[i])

b3 = (n*sxyL - sx*syL) / (n*sx2 - sx**2)
A3 = (syL - b3*sx) / n
a3 = math.exp(A3)

SSE3 = R3 = 0
for i in range(n):
    y_hat = a3**(b3*x[i])
    E = y[i] - y_hat
    SSE3 += E**2
    R3 += y[i]**2 - y_hat**2
R3 = math.sqrt(abs(R3))

print("\nPower model")
print(f"y = {a3:.4f}^({b3:.4f}x)")
print("E = y − ŷ")
print(f"SSE = Σ(E²) = {SSE3:.6f}")
print(f"R = √(Σ(y² − ŷ²)) = {R3:.6f}")

# ==================================================
# 4) Logarithmic model: y = a log(bx)
# ==================================================
sxL = sx2L = sxyL2 = 0
for i in range(n):
    lx = math.log(x[i])
    sxL += lx
    sx2L += lx**2
    sxyL2 += lx * y[i]

b4 = (n*sxyL2 - sxL*sy) / (n*sx2L - sxL**2)
a4 = (sy - b4*sxL) / n

SSE4 = R4 = 0
for i in range(n):
    y_hat = a4 * math.log(b4*x[i])
    E = y[i] - y_hat
    SSE4 += E**2
    R4 += y[i]**2 - y_hat**2
R4 = math.sqrt(abs(R4))

print("\nLogarithmic model")
print(f"y = {a4:.4f} log({b4:.4f}x)")
print("E = y − ŷ")
print(f"SSE = Σ(E²) = {SSE4:.6f}")
print(f"R = √(Σ(y² − ŷ²)) = {R4:.6f}")

# ==================================================
# 5) Exponential model: y = a e^(b x)
# ==================================================
b5 = (n*sxyL - sx*syL) / (n*sx2 - sx**2)
A5 = (syL - b5*sx) / n
a5 = math.exp(A5)

SSE5 = R5 = 0
for i in range(n):
    y_hat = a5 * math.exp(b5*x[i])
    E = y[i] - y_hat
    SSE5 += E**2
    R5 += y[i]**2 - y_hat**2
R5 = math.sqrt(abs(R5))

print("\nExponential model")
print(f"y = {a5:.4f} e^({b5:.4f}x)")
print("E = y − ŷ")
print(f"SSE = Σ(E²) = {SSE5:.6f}")
print(f"R = √(Σ(y² − ŷ²)) = {R5:.6f}")

# ==================================================
# BEST OPTION
# ==================================================
SSEs = [SSE1, SSE2, SSE3, SSE4, SSE5]
names = ["Linear", "Quadratic", "Power", "Logarithmic", "Exponential"]

best = names[SSEs.index(min(SSEs))]
print("\nBest option (minimum SSE):", best)
