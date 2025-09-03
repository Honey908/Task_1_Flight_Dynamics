#Aircraft Coordinate Frames Tool - Interactivo en Terminal

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from math import atan2, sqrt, degrees

def body_to_ned_dcm(phi, theta, psi):
    """
    Construye matriz de cosenos directores
    Parámetros:
    phi, theta, psi 
     Ángulos de actitud en grados: roll, pitch, yaw

    Retorna
    
    np.ndarray shape (3,3)
        Matriz de rotación R tal que v_ned = R @ v_body.
    """
    φ, θ, ψ = np.deg2rad([phi, theta, psi])     # Convierte deg 2 rad for sin & cos
    cφ, sφ = np.cos(φ), np.sin(φ)   # sin  & cos roll
    cθ, sθ = np.cos(θ), np.sin(θ)   # sin  & cos pitch
    cψ, sψ = np.cos(ψ), np.sin(ψ)   # sin  & cos yaw
    # Matrices de rotación
    Rz = np.array([[cψ, -sψ, 0],    # Rotacion yaw
                   [sψ, cψ,  0], 
                   [ 0,  0,  1]])
    Rx = np.array([[ 1,  0,  0],    # Rotación roll
                   [0, cφ, -sφ], 
                   [0, sφ,  cφ]])
    Ry = np.array([[cθ, 0,  sθ],    # Rotación pitch
                   [  0, 1,  0],
                   [-sθ, 0, cθ]])
    return Rz @ Rx @ Ry

def compute_angles(u, v, w):
    """Calcula ángulos aerodinámicos (α, β) a partir de la velocidad relativa al aire en BODY.

    Parámetros
    ----------
    u, v, w : float
        Componentes de velocidad en BODY (u: Xb proa, v: Yb derecha, w: Zb abajo) [m/s].

    Retorna
    -------
    (alpha_deg, beta_deg) : tuple(float, float)
        α = atan2(w, u) y β = atan2(v, sqrt(u^2 + w^2)), en grados.
    """
    V = sqrt(u*u + v*v + w*w)   #Modulo de la velocidad
    if V < 1e-6:    #Evita division por 0
        return 0.0, 0.0
    α = degrees(atan2(w, u))    #Angulo de ataque en deg
    β = degrees(atan2(v, sqrt(u*u + w*w)))  #Angulo Sideslip deg
    return α, β

def flight_path_angle(theta, alpha):
    # Calcula γ (trayectoria de vuelo) como θ − α, en grados.
    return theta - alpha

def set_axes_equal(ax):
    #Reescala limites XYZ para evitar distorsion visual
    x0,x1 = ax.get_xlim3d()
    y0,y1 = ax.get_ylim3d()
    z0,z1 = ax.get_zlim3d()
    mx = max(x1-x0, y1-y0, z1-z0)/2
    cx,cy,cz = (x0+x1)/2, (y0+y1)/2, (z0+z1)/2
    ax.set_xlim3d(cx-mx, cx+mx)
    ax.set_ylim3d(cy-mx, cy+mx)
    ax.set_zlim3d(cz-mx, cz+mx)

def plot_enhanced(case_name, vel_body, vel_rel, vel_ned, wind_body, dcm_b2n, theta):
    #Genera figura con vista 3D de avion, ejes y grafico de barras para alpha beta y gamma
    fig = plt.figure(constrained_layout=True, figsize=(12,6))
    gs = fig.add_gridspec(1, 2, width_ratios=[2,1])

    # 3D subplot
    ax3 = fig.add_subplot(gs[0,0], projection='3d')     #Ejes en 3D
    ax3.set_title(f"{case_name} — Aeronave 3D", fontsize=12, fontweight='bold')

    # Polígonos: fuselage y wing
    fuselage = np.array([[-0.8,0,0],[1.2,0.15,0],[1.2,-0.15,0]])    #Triangulo fuselaje
    wing     = np.array([[0,0,0],[0.5,-1.2,0],[0.5,1.2,0]])     #Triangulo ala
    #Transforma a NED y plotea los poligonos
    for tri in [fuselage, wing]:
        pts = (dcm_b2n @ tri.T).T
        poly = Poly3DCollection([pts], facecolor='silver', edgecolor='k', alpha=0.7)
        ax3.add_collection3d(poly)

    # Ejes BODY con etiquetas
    for vec,col,lab in zip(np.eye(3), ['r','g','b'], ['Xb','Yb','Zb']):
        v = dcm_b2n @ vec
        ax3.quiver(0,0,0, *v, length=1.0, color=col, linewidth=2)
        ax3.text(*(v*1.1), lab, color=col, fontsize=9)

    # Vectores de velocidad
    if np.linalg.norm(vel_rel) > 1e-6:      #Revisa si hay vel relativa
        vel_rel_norm = vel_rel/np.linalg.norm(vel_rel)  # Normaliza el vector vel_rel
        ax3.quiver(0,0,0, *vel_rel_norm, length=1.0, color='purple', linestyle='--', linewidth=2)
        ax3.text(*(vel_rel_norm*1.1), 'V_rel', color='purple', fontsize=9)

    if np.linalg.norm(vel_ned) > 1e-6:      # Reisa si hay vel en NED
        vel_ned_norm = vel_ned/np.linalg.norm(vel_ned)      # Normaliza vector vel_ned
        ax3.quiver(0,0,0, *vel_ned_norm, length=1.0, color='orange', linestyle='--', linewidth=2)
        ax3.text(*(vel_ned_norm*1.1), 'V_ned', color='orange', fontsize=9)

    ax3.set_xlabel('N'); ax3.set_ylabel('E'); ax3.set_zlabel('D')   #Etiqueta para NED
    ax3.auto_scale_xyz([-1,1],[-1,1],[-1,1])    #Rango inicial simétrico
    set_axes_equal(ax3)     #Escala igual en los 3 ejes

    # 2D subplot ángulos
    ax2 = fig.add_subplot(gs[0,1])
    α, β = compute_angles(*vel_rel)
    γ = flight_path_angle(theta, α)

    #Barras con colores diferentes
    bars = ax2.bar(['α','β','γ'], [α,β,γ], color=['#E74C3C','#3498DB','#27AE60'], alpha=0.8)
    ax2.set_title("Ángulos Aerodinámicos", fontweight='bold')
    ax2.set_ylabel("°")

    #Leyenda de cada barra
    for bar, val in zip(bars, [α,β,γ]):
        ax2.text(bar.get_x()+bar.get_width()/2, val+0.2, f"{val:.2f}°",
                 ha='center', va='bottom', fontsize=9)

    plt.show()

def process_case(case_name, u_kmh, v_kmh, w_kmh, phi, theta, psi, wind_ned_kmh):
    #Procesa un caso manual o predefinido y plotea resultados y graficos 
    print(f"\n=== {case_name} ===")

    # Convertir km/h → m/s
    u, v, w = np.array([u_kmh, v_kmh, w_kmh]) * 1000/3600
    wind_ned = np.array(wind_ned_kmh) * 1000/3600

    # Cálculos
    vel_body = np.array([u,v,w])
    dcm_b2n = body_to_ned_dcm(phi, theta, psi)
    wind_body = dcm_b2n.T @ wind_ned
    vel_rel = vel_body + wind_body
    vel_ned = dcm_b2n @ vel_body

    α, β = compute_angles(*vel_rel)
    γ = flight_path_angle(theta, α)

    # Salida texto
    print(f"α = {α:.4f}°, β = {β:.4f}°, γ = {γ:.4f}°")
    print(f"Vel Body [m/s]: {vel_body}")
    print(f"Vel Rel Aire:  {vel_rel}")
    print(f"Wind BODY [m/s]: {wind_body}")

    # Gráficos
    plot_enhanced(case_name, vel_body, vel_rel, vel_ned, wind_body, dcm_b2n, theta)

def user_input_case():
    """Maneja entrada manual del usuario"""
    u_kmh = float(input("u (forward km/h): "))
    v_kmh = float(input("v (lateral km/h): "))
    w_kmh = float(input("w (vertical km/h): "))
    φ = float(input("φ (roll deg): "))
    θ = float(input("θ (pitch deg): "))
    ψ = float(input("ψ (yaw deg): "))

    # Viento cruzado
    resp = input("¿Viento cruzado? (si/no): ").strip().lower()
    if resp in ('si','s'):
        N_kmh = float(input("  Viento North (km/h): "))
        E_kmh = float(input("  Viento East  (km/h): "))
        D_kmh = float(input("  Viento Down  (km/h): "))
        wind_ned_kmh = [N_kmh, E_kmh, D_kmh]
    else:
        wind_ned_kmh = [0, 0, 0]

    process_case("Entrada Usuario", u_kmh, v_kmh, w_kmh, φ, θ, ψ, wind_ned_kmh)

def predefined_cases():
    """Ejecuta los casos predefinidos A, B, C, D, E"""
    cases = [
        # Case A: No wind, straight-and-level flight
        {
            "name": "Case A: Straight & Level (No Wind)",
            "u_kmh": 180.0, "v_kmh": 0.0, "w_kmh": 0.0,
            "phi": 0.0, "theta": 0.0, "psi": 0.0,
            "wind_ned_kmh": [0.0, 0.0, 0.0]
        },

        # Case B: Crosswind vector present
        {
            "name": "Case B: Crosswind Present",
            "u_kmh": 180.0, "v_kmh": 54.0, "w_kmh": 0.0,
            "phi": 5.0, "theta": 0.0, "psi": 8.5,
            "wind_ned_kmh": [0.0, 54.0, 0.0]
        },

        # Case C: Climb with wind
        {
            "name": "Case C: Climb with Wind",
            "u_kmh": 160.0, "v_kmh": 25.0, "w_kmh": -35.0,
            "phi": 3.0, "theta": 6.0, "psi": 5.0,
            "wind_ned_kmh": [18.0, 36.0, -7.0]
        },

        # Case D: Steep Descent with Tailwind 
        {
            "name": "Case D: Steep Descent with Tailwind",
            "u_kmh": 200.0, "v_kmh": 0.0, "w_kmh": 50.0,
            "phi": 0.0, "theta": -8.0, "psi": 180.0,
            "wind_ned_kmh": [-25.0, 0.0, 15.0]
        },

        # Case E: Banking Turn with Strong Crosswind 
        {
            "name": "Case E: Banking Turn with Strong Crosswind",
            "u_kmh": 150.0, "v_kmh": 30.0, "w_kmh": 10.0,
            "phi": 25.0, "theta": 2.0, "psi": 45.0,
            "wind_ned_kmh": [15.0, -40.0, 8.0]
        }
    ]

    for case in cases:  # Ejecuta cada uno de los casos
        process_case(
            case["name"],
            case["u_kmh"], case["v_kmh"], case["w_kmh"],
            case["phi"], case["theta"], case["psi"],
            case["wind_ned_kmh"]
        )

def main():
    print("\nAircraft Coordinate Frames Tool")

    while True:
        print("\nSeleccione modo:")
        print("1. Entrada manual")
        print("2. Casos predefinidos A, B, C, D, E")
        print("3. Salir")

        choice = input("Opción (1/2/3): ").strip()

        if choice == "1":   #Opc 1 solicita user data
            user_input_case()
        elif choice == "2":     # Opc 2 ejecuta los casos precargados
            predefined_cases()
        elif choice == "3":     # Sale del programa
            print("¡Hasta luego!")
            break
        else:       # Evita que se introduzcan opc inexistentes
            print("Opción inválida. Intente de nuevo.")

if __name__ == "__main__":
    main()