import minari
import numpy as np
import matplotlib.pyplot as plt

ds = minari.load_dataset("QuadX-Hover-v4/dataset-14-fixednew-10M-v3")
env = ds.recover_environment(render_mode="human")

def get_xyz(ep):
    obs = ep.observations
    return np.asarray(obs)[:, 10:13]

'''
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection='3d')

for ep in ds.sample_episodes(10):
    xyz = get_xyz(ep)
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], alpha=0.6)
    ax.scatter(*xyz[0], marker='o', s=20, color='green')
    ax.scatter(*xyz[-1], marker='x', s=30, color='red')

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
plt.show()
'''


for i in range(10):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    xyz = get_xyz(ds[i])
    axs[0].plot(xyz[:, 0], xyz[:, 1], alpha=0.5)
    axs[1].plot(xyz[:, 0], xyz[:, 2], alpha=0.5)
    axs[2].plot(xyz[:, 1], xyz[:, 2], alpha=0.5)

    for a, t in zip(axs, ["xy", "xz", "yz"]):
        a.set_title(t)
    plt.show()
