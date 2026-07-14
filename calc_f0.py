import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from mechanize import Browser
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup
from selenium.webdriver.common.by import By
import time
from tifffile import imwrite
from skimage.transform import resize


save = True
plot_f1f2 = False
rescale = True

data_file = "/Users/danielhodge/Desktop/NanoDataSLAC_98.3fs.dat"


with open(data_file, 'r') as f:
    lines = f.readlines()

header_lines = lines[:12]
print("HEADER INFO:")
for line in header_lines:
    print(line.strip())

print("---------------------------------------------------------------------------------------------------------")

with open(data_file, 'r') as f:
    for line in f:
        if "Dimensions" in line:
            parts = line.strip().split(":")[-1].split()
            iy_len, iz_len, ix_len = map(int, parts)

        if "Sizes (cm)" in line:
            parts = line.strip().split(":")[-1].split()
            fov_y, fov_z, fov_x = map(float, parts)

        if "Max electron density" in line:
            parts = line.strip().split(":")[-1].split()
            max_electron_density = np.array(parts, np.float64)[0]

print(f"iy_len = {iy_len}, iz_len = {iz_len}, ix_len = {ix_len}")
print(f"Y = {fov_y}, Z = {fov_z}, X = {fov_x}")
print(f"max_electron_density = {max_electron_density}")

print("---------------------------------------------------------------------------------------------------------")

data = np.loadtxt(data_file, skiprows=13)
iy, iz, ix = data[:, 0].astype(int), data[:, 1].astype(int), data[:, 2].astype(int)
electron_densities, ion1_densities, charge1, ion2_densities, charge2 = data[:, 3:].T  # Electron density in units atoms/cc

dx = fov_x / ix_len  # cm
dy = fov_y / iy_len  # cm
dz = fov_z / iz_len  # cm
extent_x = ix_len * dx * 1e7  # nm
extent_y = iy_len * dy * 1e7  # nm
extent_z = iz_len * dz * 1e7  # nm

E = 9000  # eV
hbar = 6.58211928e-16  # eV*s
omega = E / hbar  # 1/s
c = 2.99792458e10  # cm/s
r_e = 2.82e-13  # cm
lam = 2 * np.pi * c * hbar / E  # cm
k0 = 2 * np.pi / lam  # 1/cm

gs_K_edge = 2  # Number of electrons associated with a K-edge resonance
gs_L_edge = 8  # Number of electrons associated with a L-edge resonance
gs_M_edge = 16  # Number of electrons associated with a M-edge resonance
K_edge_eV = 8332.8  # eV
L_edge_eV = 852.7  # eV
M_edge_eV = 66.2  # eV
omega_s_K_edge = K_edge_eV / hbar  # 1/s
omega_s_L_edge = L_edge_eV / hbar  # 1/s
omega_s_M_edge = M_edge_eV / hbar  # 1/s
gamma_K_edge = 1e-2 * omega_s_K_edge  # We assume gamma = 1e-2 * omega_s
gamma_L_edge = 1e-2 * omega_s_L_edge  # We assume gamma = 1e-2 * omega_s
gamma_M_edge = 1e-2 * omega_s_M_edge  # We assume gamma = 1e-2 * omega_s

# We assume omega >> omega_s
f01_K_edge = gs_K_edge * (omega**2 - omega_s_K_edge**2) / (omega**2 - 2*omega_s_K_edge**2 + gamma_K_edge**2)
f01_L_edge = gs_L_edge * (omega**2 - omega_s_L_edge**2) / (omega**2 - 2*omega_s_L_edge**2 + gamma_L_edge**2)
f01_M_edge = gs_M_edge * (omega**2 - omega_s_M_edge**2) / (omega**2 - 2*omega_s_M_edge**2 + gamma_M_edge**2)
f01_total = f01_K_edge + f01_L_edge + f01_M_edge
print("f01 using f0 on page 64 in Atwood: ", f01_total)

rho_nickel = 8.902  # g/cc -- From CXRO --> density of nickel
A = 58.6934  # g/mol -- Atomic weight of the atom --> See periodic table in Atwood book
avo_num = 6.02214e23  # atoms/mol -- Avogadro's number
n_a = rho_nickel * avo_num / A  # Page 20 Atwood
print(n_a)

delta = electron_densities * r_e * lam**2 * f01_total / (2 * np.pi)
delta = delta.reshape(ix_len, iy_len, iz_len)
delta_2d = np.sum(delta, axis=0)

phase = -k0 * delta_2d * dx

plt.figure()
plt.imshow(phase, cmap='Greys_r', extent=(-extent_y / 2, extent_y / 2, -extent_z / 2, extent_z / 2))
plt.title("Phase")
plt.xlabel("y [nm]")
plt.ylabel("z [nm]")
plt.colorbar()
plt.show()

# print("-------------------------------------------------------------------------------------------------------------")
#
# url = "https://henke.lbl.gov/optical_constants/asf.html"
# element = "Ni"
# chrome_options = Options()
# driver = webdriver.Chrome(options=chrome_options)  # Opens Chrome
#
# driver.get(url)
# time.sleep(0.5)
# driver.find_element(By.LINK_TEXT, element).click()
# time.sleep(0.5)
# html = driver.page_source
# soup = BeautifulSoup(html, 'html.parser')
# pre_tag = soup.find('pre')  # Obtains preformatted text which is to be presented exactly as written in the HTML file
# data_text = pre_tag.get_text()
#
# lines = data_text.splitlines(True)  # Splits string into a list
# data = lines[1:]  # Skip the header (first line)
# E_vals, f1_vals, f2_vals = np.loadtxt(data, unpack=True)
#
# plt.figure()
# plt.loglog(E_vals, f1_vals, color='blue', label='f1')
# plt.loglog(E_vals, f2_vals, color='red', label='f2')
# plt.title('Energies vs f1/f2 Values for ' + element, fontsize=18)
# plt.xlabel('Photon Energy [eV]', fontsize=14)
# plt.ylabel('f1/f2 Values', fontsize=14)
# plt.legend()
# plt.show()
#
# # Interpolation to find the most accurate delta value for Ni corresponding to a specific beam energy
# interp_f1 = interp1d(E_vals, f1_vals, kind='cubic')
# f1 = interp_f1(E)
# interp_f2 = interp1d(E_vals, f2_vals, kind='cubic')
# f2 = interp_f2(E)
#
# print("f01 for " + element + " at " + str(E) + " eV is:", f1)
# print("f02 for " + element + " at " + str(E) + " eV is:", f2)
#
#
# delta = electron_densities * r_e * lam**2 * f1 / (2 * np.pi)
# delta = delta.reshape(ix_len, iy_len, iz_len)
# delta_2d = np.sum(delta, axis=0)
# phase = -k0 * delta_2d * dx
#
# plt.figure()
# plt.imshow(phase, cmap='Greys_r', extent=(-extent_y / 2, extent_y / 2, -extent_z / 2, extent_z / 2))
# plt.title("Phase")
# plt.xlabel("y [nm]")
# plt.ylabel("z [nm]")
# plt.colorbar()
# plt.show()


# # rho_nickel = 8.902  # g/cc -- From CXRO --> density of nickel
# # A = 58.6934  # g/mol -- Atomic weight of the atom --> See periodic table in Atwood book
# # avo_num = 6.02214e23  # atoms/mol -- Avogadro's number
# # n_a = rho_nickel * avo_num / A  # Page 20 Atwood
# # print("Nickel atom density (atoms/cc):", n_a)
#
