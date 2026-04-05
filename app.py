import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# TITLE
# -----------------------------
st.title("📊 AI Learning App User Growth Model")

st.write("Simulating app growth using Logistic Model")

# -----------------------------
# SIDEBAR CONTROLS
# -----------------------------
st.sidebar.header("⚙️ Parameters")

K = st.sidebar.slider("Max Users (K)", 1000, 50000, 10000)
r = st.sidebar.slider("Growth Rate (r)", 0.1, 1.0, 0.3)
P0 = st.sidebar.slider("Initial Users", 10, 1000, 100)
drop_rate = st.sidebar.slider("Drop Rate (%)", 0.0, 0.2, 0.05)

# Time
t = np.linspace(0, 50, 100)

# -----------------------------
# LOGISTIC FUNCTION
# -----------------------------
def logistic_growth(t, K, r, P0):
    return K / (1 + ((K - P0) / P0) * np.exp(-r * t))

# -----------------------------
# CALCULATIONS
# -----------------------------
total_users = logistic_growth(t, K, r, P0)
new_users = np.diff(total_users, prepend=total_users[0])
dropped_users = total_users * drop_rate
active_users = total_users - dropped_users

# Peak growth
peak_index = np.argmax(new_users)
peak_time = t[peak_index]
peak_value = new_users[peak_index]

# -----------------------------
# OUTPUT TEXT
# -----------------------------
st.subheader("📌 Peak Growth Info")
st.write(f"Peak Growth Day: {peak_time:.2f}")
st.write(f"Max New Users in a Day: {int(peak_value)}")

# -----------------------------
# PLOT
# -----------------------------
fig, ax = plt.subplots()

ax.plot(t, total_users, label="Total Users")
ax.plot(t, active_users, label="Active Users")
ax.plot(t, new_users, label="New Users")
ax.plot(t, dropped_users, label="Dropped Users")

ax.scatter(peak_time, peak_value)

ax.set_title("User Growth Model")
ax.set_xlabel("Time (Days)")
ax.set_ylabel("Users")
ax.legend()
ax.grid()

st.pyplot(fig)

# -----------------------------
# FOOTER
# -----------------------------
st.write("✅ Built using Streamlit + Logistic Growth Model")