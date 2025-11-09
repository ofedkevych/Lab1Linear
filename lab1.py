import numpy as np
import kagglehub
import matplotlib.pyplot as plt
import os
path = kagglehub.dataset_download("balraj98/modelnet40-princeton-3d-object-dataset")

print("Path to dataset files:", path)
X = np.array([
    [0, 2, 4, 3.5, 5, 3.5, 4, 2, 0],
    [0, 1, 2, 1.2, 0, -1.2, -2, -1, 0]
])
def plot_shape(X, color='blue', label=None):
    plt.plot(X[0], X[1], color=color, linewidth=2, label=label)

def stretch(X, a, b):
    A = np.array([[a, 0],[0, b]])
    print("Stretch matrix:\n", A)
    return A @ X.copy()

def shear(X, a, b):
    A = np.array([[1, a],[b, 1]])
    print("Shear matrix:\n", A)
    return A @ X.copy()

def reflection(X, a, b):
    denom = a**2 + b**2
    A = np.array([
        [(a**2 - b**2)/denom, 2*a*b/denom],
        [2*a*b/denom, (b**2 - a**2)/denom]
    ])
    print("Reflection matrix:\n", A)
    return A @ X.copy()

def rotation(X, theta):
    A = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)]
    ])
    print("Rotation matrix:\n", A)
    return A @ X.copy()

axis_limits = [-20, 50, -25, 25]

plt.figure(figsize=(12, 12))

X_stretch = stretch(X, 4, 0.5)
plt.subplot(2, 2, 1)
plot_shape(X, 'blue', 'Original')
plot_shape(X_stretch, 'red', 'Stretched')
plt.axis(axis_limits)
plt.legend()
plt.title("Stretch (a=4, b=0.5)")
plt.grid(True)

X_shear = shear(X, 2, 1)
plt.subplot(2, 2, 2)
plot_shape(X, 'blue', 'Original')
plot_shape(X_shear, 'green', 'Sheared')
plt.axis(axis_limits)
plt.legend()
plt.title("Shear (a=2, b=1)")
plt.grid(True)

X_reflect = reflection(X, 1, 1)
plt.subplot(2, 2, 3)
plot_shape(X, 'blue', 'Original')
plot_shape(X_reflect, 'purple', 'Reflected')
plt.axis(axis_limits)
plt.legend()
plt.title("Reflection about line y=x")
plt.grid(True)

X_rotate = rotation(X, np.pi / 4)
plt.subplot(2, 2, 4)
plot_shape(X, 'blue', 'Original')
plot_shape(X_rotate, 'orange', 'Rotated')
plt.axis(axis_limits)
plt.legend()
plt.title("Rotation (45°)")
plt.grid(True)

plt.tight_layout()
plt.show()

# task 2

stretch_A = np.array([[1.5, 0],[0, 0.7]])
shear_A   = np.array([[1, 0.5],[0, 1]])
rotation_A = np.array([
    [np.cos(np.pi/4), -np.sin(np.pi/4)],
    [np.sin(np.pi/4),  np.cos(np.pi/4)]
])

# applied right-to-left) ---
comb1 = rotation_A @ shear_A @ stretch_A   # Stretch → Shear → Rotate
comb2 = shear_A @ rotation_A @ stretch_A   # Stretch → Rotate → Shear
comb3 = stretch_A @ rotation_A @ shear_A   # Shear → Rotate → Stretch

combinations = {
    "Stretch → Shear → Rotate": comb1,
    "Stretch → Rotate → Shear": comb2,
    "Shear → Rotate → Stretch": comb3
}

plt.figure(figsize=(12, 12))
for i, (title, A) in enumerate(combinations.items(), 1):
    print(f"\n {title} ")
    print("Composite matrix:\n", A)
    X_new = A @ X
    plt.subplot(2, 2, i)
    plot_shape(X, 'blue', 'Original')
    plot_shape(X_new, 'red', 'Transformed')
    plt.axis(axis_limits)
    plt.legend()
    plt.title(title)
    plt.grid(True)

plt.tight_layout()
plt.show()
print("the order of transformations does affect the result.")

# task 3
def read_off(file_path):
    with open(file_path, 'r') as f:
        if 'OFF' != f.readline().strip():
            raise ValueError('Not a valid OFF file.')
        n_verts, n_faces, _ = map(int, f.readline().strip().split())
        verts = [list(map(float, f.readline().strip().split())) for _ in range(n_verts)]
    return np.array(verts).T

def plot_3d(ax, X, title="3D Object", color='blue'):
    ax.scatter3D(X[0], X[1], X[2], c=color, s=2)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.set_box_aspect([1,1,1])
    ax.grid(True)

def rotate_xy(X, theta):
    A = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta),  np.cos(theta), 0],
        [0, 0, 1]
    ])
    print("\nXY-plane (Z-axis) rotation matrix:\n", A)
    return A @ X.copy(), A

def rotate_yz(X, theta):
    A = np.array([
        [1, 0, 0],
        [0, np.cos(theta), -np.sin(theta)],
        [0, np.sin(theta),  np.cos(theta)]
    ])
    print("\nYZ-plane (X-axis) rotation matrix:\n", A)
    return A @ X.copy(), A

def rotate_xz(X, theta):
    A = np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)]
    ])
    print("\nXZ-plane (Y-axis) rotation matrix:\n", A)
    return A @ X.copy(), A
# airplane example
off_path = os.path.join(
    path,
    "ModelNet40", "airplane", "train", "airplane_0007.off"
)
# off_path = os.path.join(
#     path,
#     "ModelNet40", "chair", "train", "chair_0001.off"
# )
X3 = read_off(off_path)
print("\nLoaded 3D model:", off_path)
print("Model shape:", X3.shape)

theta = np.pi / 4

X_xy, A_xy = rotate_xy(X3, theta)
X_yz, A_yz = rotate_yz(X3, theta)
X_xz, A_xz = rotate_xz(X3, theta)

# Task 4
# Order: XY → YZ → XZ
combined_matrix = A_xz @ A_yz @ A_xy
print("\nCombined rotation matrix (XY→YZ→XZ):\n", combined_matrix)
X_combined = combined_matrix @ X3

fig = plt.figure(figsize=(14, 10))
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
plot_3d(ax1, X3, "Original Model", color='gray')

ax2 = fig.add_subplot(2, 3, 2, projection='3d')
plot_3d(ax2, X_xy, "Rotation 45° about Z-axis (XY)", color='red')

ax3 = fig.add_subplot(2, 3, 3, projection='3d')
plot_3d(ax3, X_yz, "Rotation 45° about X-axis (YZ)", color='green')

ax4 = fig.add_subplot(2, 3, 4, projection='3d')
plot_3d(ax4, X_xz, "Rotation 45° about Y-axis (XZ)", color='orange')

ax5 = fig.add_subplot(2, 3, 5, projection='3d')
plot_3d(ax5, X_combined, "Combined Rotations (XY→YZ→XZ)", color='purple')
plt.tight_layout()
plt.show()
print("1️ Each rotate the model around different axis.")
print("2️ All matrices are orthogonal with determinant = 1 → they do not change shape.")
print("3️ The combined rotation applies them one by one, changing order changes the final positiom.")
