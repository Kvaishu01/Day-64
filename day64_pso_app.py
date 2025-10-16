import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# PSO Implementation
class Particle:
    def __init__(self, dim):
        self.position = np.random.uniform(-10, 10, dim)
        self.velocity = np.random.uniform(-1, 1, dim)
        self.best_position = self.position.copy()
        self.best_value = float("inf")

def objective_function(x):
    # Example: Sphere function
    return np.sum(x**2)

def PSO(num_particles=30, dim=2, max_iter=100):
    particles = [Particle(dim) for _ in range(num_particles)]
    global_best_value = float("inf")
    global_best_position = np.zeros(dim)

    w, c1, c2 = 0.7, 1.5, 2.0  # inertia, cognitive, social parameters

    history = []

    for _ in range(max_iter):
        for p in particles:
            value = objective_function(p.position)
            if value < p.best_value:
                p.best_value = value
                p.best_position = p.position.copy()

            if value < global_best_value:
                global_best_value = value
                global_best_position = p.position.copy()

        for p in particles:
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            p.velocity = (w * p.velocity +
                          c1 * r1 * (p.best_position - p.position) +
                          c2 * r2 * (global_best_position - p.position))
            p.position += p.velocity

        history.append(global_best_value)

    return global_best_position, global_best_value, history


# Streamlit UI
st.title("🐦 Particle Swarm Optimization (PSO)")
st.write("An interactive demo of PSO — inspired by bird flocking behavior for global optimization.")

num_particles = st.slider("Number of Particles", 10, 100, 30)
max_iter = st.slider("Number of Iterations", 10, 500, 100)
dim = st.selectbox("Problem Dimension", [1, 2, 3], index=1)

if st.button("Run PSO Optimization"):
    best_pos, best_val, history = PSO(num_particles, dim, max_iter)

    st.success(f"✅ Best Solution Found: {best_pos}")
    st.write(f"Minimum Value of Objective Function: {best_val:.4f}")

    fig, ax = plt.subplots()
    ax.plot(history)
    ax.set_title("PSO Convergence Curve")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Objective Value")
    st.pyplot(fig)
