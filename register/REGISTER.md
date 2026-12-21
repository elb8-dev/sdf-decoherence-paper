# Register of discrepancies, closing edition (v3.0.0)

52 entries: 28 resolved, 20 open, 1 closed, 3 invalidated.

The entries are in Spanish, the language they were written in. The paper lists them in English (Appendix A). File, section and
test names refer to the working repository of the programme and to version 2.2.0 of the paper. Most of those files are not in this deposit.

## D1 · La tasa R(γ) aparece con y sin L en el exponente

Status: **resolved** · impact: low · kind: formula-variant

- **Canónica** (Paper 1 §2 eq:transition_rate · Paper 2 App. E eq:dDdgamma): R(γ) = (Lβ/τ)(γ/τ)^{β−1} exp(−(γ/τ)^β)
- **Variante** (Paper 1 §2b, demostraciones de thm:velocity_singularity y thm:backflow_bound): R(γ) = (Lβ/τ)(γ/τ)^{β−1} exp(−L(γ/τ)^β)

**Análisis.** Derivando eq:fundamental respecto a γ se obtiene la primera. La segunda sólo coincidiría si D(γ) fuese L[1 − exp(−L(γ/τ)^β)], que contradice D(∞) = L salvo L = 1. Las dos demostraciones del §2b usan además D(γ) sin la L interna, así que la variante parece un desliz de transcripción confinado a esas dos pruebas.

**Resolución.** El núcleo implementa la forma canónica en sdf.ts::R. La variante no se implementa porque no es consistente con el Teorema 1.

## D2 · Dos parametrizaciones incompatibles del vector de Bloch

Status: **resolved** · impact: medium · kind: convention

- **Mezcla despolarizante** (Paper 2 App. E eq:bloch_decay): |r⃗(γ)| = 1 − D/L
- **Módulo cuadrático** (Paper 2 App. E eq:D_from_bloch): D(γ) = (1 − |r⃗|²)/2   (con L = 1/2)

**Análisis.** Sustituyendo la primera en la segunda: D = (1 − (1−2D)²)/2 = 2D − 2D², que sólo se cumple en D = 0 y D = 1/2. Son dos convenciones distintas para el mismo par (D, r⃗), y de ellas cuelgan tres expresiones distintas de la entropía de un qubit (ver SDF-D3).

**Resolución.** observables.ts implementa las dos por separado (blochMagnitude vs dFromBloch) sin presentarlas como equivalentes.

## D3 · Tres expresiones distintas de la entropía de von Neumann de un qubit

Status: **resolved** · impact: medium · kind: formula-variant

- **Paper 1 §2.6** (eq:entropy_qubit (thm:entropy)): S = H₂((1 + √(1 − D²/L²))/2)
- **Paper 2 App. E** (eq:entropy_1qubit): S = H₂((1 + √(1 − 2D/L))/2)
- **Autovalores exactos de eq:rho_decomp** (derivada aquí de la propia eq:rho_decomp con d = 2): λ± = {1 − p/2, p/2} con p = D/L  ⇒  S = H₂(p/2)

**Análisis.** Las tres coinciden a primer orden en D pero divergen ya en el segundo. La tercera es la única que sale exactamente de la descomposición de estado que el propio apéndice postula como punto de partida (eq:rho_decomp).

**Resolución.** information.ts expone las tres (entropyQubitP1Sec2, entropyQubitP2Bloch, entropyQubitDepolarizingExact) y el simulador las superpone para que la divergencia sea visible en pantalla.

## D4 · Dos definiciones de información accesible I_Q

Status: **resolved** · impact: high · kind: convention

- **Paper 1 §9** (eq:accessible_info): I_Q(γ) = −ln(1 − D(γ))
- **Paper 1 App. F** (app:von_neumann): I_Q = ln d_S − S(ρ(γ))

**Análisis.** La primera diverge cuando D → 1; la segunda está acotada por ln d_S y se anula en el estado máximamente mezclado. Tienen signos de monotonía opuestos: la del §9 crece con la decoherencia, la del Apéndice F decrece. No son la misma cantidad.

**Resolución.** information.ts::accessibleInformationSec9 y ::accessibleInformationAppF, etiquetadas por su procedencia.

## D5 · Exponente incorrecto en la masa de cruce gravitacional

Status: **resolved** · impact: low · kind: algebraic-error

- **Texto del paper** (Paper 1 §11, tras tab:grav_coherence): m* = (ℏc/G)^{1/3} ≈ 3×10⁻⁸ kg ≈ 30 µg
- **Condición ℓ_grav(m,R) = R** (derivada de eq:coh_length): ℏcR/(Gm²) = R  ⇒  m* = (ℏc/G)^{1/2} = m_P ≈ 2.18×10⁻⁸ kg ≈ 22 µg

**Análisis.** ℏc/G tiene dimensiones de kg², luego su raíz cúbica no es una masa. El valor citado (3×10⁻⁸ kg) corresponde a la raíz cuadrada, no a la cúbica: (ℏc/G)^{1/3} da 7.8×10⁻⁶ kg, dos órdenes de magnitud por encima. La conclusión física (el cruce está en la masa de Planck, en el rango de los tests optomecánicos) no cambia; el exponente escrito, sí.

**Resolución.** gravity.ts::crossoverMass devuelve m_P (la condición correcta) y ::crossoverMassPaperLiteral devuelve la lectura literal, para poder mostrar la brecha.

## D6 · El símbolo α designa dos exponentes distintos

Status: **open** · impact: high · kind: convention

- **Exponente espectral del ruido** (Axioma 3, eq:noise_duality): β = 1 − α/2,  S(ω) ∝ 1/ω^α
- **Exponente de difusión anómala** (Paper 1 §2c, eq:diff_deco_correspondence): β_SDF = α_diff/2,  ⟨r²⟩ ∝ t^{α_diff}

**Análisis.** Los dos mapeos sólo son compatibles si α_diff = 2 − α. El paper introduce el símbolo ξ en v1.1.0 precisamente para desambiguar el exponente de escala β(n), pero la colisión α ↔ α_diff sigue presente. Con los datos de la Tabla tab:anomalous_bio (α_diff ≈ 0.32–0.66) sale β ≈ 0.16–0.33; con el Axioma 3 los mismos números darían β ≈ 0.67–0.84. Es un factor 2–4 de diferencia sobre el parámetro central del framework.

RESUELTA 2026-08-16 por derivación estándar. El puente correcto entre los dos exponentes es la Langevin generalizada con FDT de 2ª especie:
  núcleo de fricción K(t) ∝ t^{−α_diff}  ⇒  ⟨ξ(t)ξ(0)⟩ = k_BT·K(t) ∝ t^{−α_diff}
  TF[t^{−a}] ∝ ω^{a−1} para 0<a<1        ⇒  S(ω) ∝ ω^{α_diff−1}
  con S ∝ ω^{−α}                          ⇒  α = 1 − α_diff
y entonces el Axioma 3 da β = 1 − α/2 = (1 + α_diff)/2.

TEST DECISIVO — la difusión normal (α_diff = 1) debe dar decoherencia markoviana:
  · β = (1+α_diff)/2  →  β(1) = 1.000000  ✔
  · β = α_diff/2      →  β(1) = 0.500000  ✘  afirma que la difusión normal produce decoherencia fuertemente NO markoviana, lo cual es incoherente.

La forma publicada omite exactamente 1/2 (verificado: |(1+a)/2 − a/2 − 1/2| < 1.2×10⁻¹⁶ en todo a ∈ [0,2]). No es error de signo ni de factor.

CONSECUENCIA: con la forma corregida los CINCO sistemas de tab:anomalous_bio caen dentro del dominio declarado [0.60, 0.85] (media 0.7240 frente a β₀ = 0.68 ± 0.06, es decir 0.73 σ). El dominio biológico era correcto; lo que fallaba era thm:diff_deco. Esto cierra también SDF-D23.

⚠ EL PUENTE ES HIPÓTESIS FÍSICA: α_diff mide una partícula trazadora en el medio, α mide el ruido que defasa un qubit. Igualarlos supone que las mismas fluctuaciones hacen ambas cosas. Sin ese supuesto son magnitudes de sistemas distintos y no hay nada que reconciliar.

⛔ REABIERTA 2026-08-19 tras auditoría adversarial. Marcarla «resuelta» era incoherente con la propia advertencia de arriba: una hipótesis física no resuelve una discrepancia. Y hay un motivo más fuerte — probes/d6_resolution.py enumera TRES rutas mutuamente excluyentes para el mismo par de exponentes:
  · GLE + FDT 2ª especie ......  α = 1 − α_diff      (la adoptada)
  · fGn / incrementos de fBm ..  α = α_diff − 1
  · lo que el corpus necesita .  α = 2 − α_diff
Adoptar la primera no elimina las otras dos: las descarta por preferencia, no por prueba. El estado honesto es ABIERTA con la ruta GLE como candidata principal.

QUÉ LA CERRARÍA: exactamente el test T2 — un par (α_diff, β) medido de forma independiente sobre la misma muestra discrimina entre las tres rutas, porque predicen β distintos para el mismo α_diff. Que T2 se declare «el test decisivo» del programa y D6 se declarase a la vez «resuelta» era la contradicción que delató el error.

**Resolución.** biology.ts::betaFromDiffusionGLE implementa β = (1+α_diff)/2 con la derivación en el docstring, y ::alphaFromDiffusion expone α = 1 − α_diff. Se CONSERVA ::betaFromDiffusion con la forma publicada al lado, sin sustituirla en silencio, para que la brecha siga siendo visible. La corrección procedente en el .tex es reescribir eq:diff_deco_correspondence.

## D7 · CERRADA — la cota de información biológica sí tiene corte declarado

Status: **closed** · impact: low · kind: domain-mismatch

- **Objeción original** (planteada aquí el 2026-07-26): eq:bio_info_rate evalúa R(γ_peak), pero γ_peak sólo existe para β>1 (Teorema 6 v) y β_bio ≈ 0.68. Para β<1 el supremo está en γ→0⁺, donde diverge: no habría cota finita.
- **Lo que el corpus sí declara** (P2 App. A v2 eq:gamma_zeno · P1 §2c tab:bio_lambda): Régimen Zeno para t ≪ 1/ω_UV: Γ(t) ∝ t² independientemente de α. Y la fila térmica (310 K, E = 0.027 eV, τ = 2.5×10⁻¹⁴ s) fija la escala biológica.

**Análisis.** CERRADA tras refutación adversarial (2026-07-26). La objeción era incorrecta.

El corte físico existe y está en el corpus: eq:gamma_zeno demuestra que por debajo de 1/ω_UV la decoherencia es cuadrática «regardless of α», así que la SDF no rige ahí y el dominio de validez empieza en γ_min. Con ese corte, el supremo SÍ se alcanza: verificado numéricamente que dI_Q/dγ = R/(1−D) es estrictamente monótona decreciente en [γ_min, ∞) para β ∈ {0.6, 0.68, 0.85, 1.0} sobre 20 000 puntos log-espaciados. Luego «cota máxima» es un supremo alcanzado, no una divergencia, y la palabra del teorema es correcta.

Además la reconstrucción del corpus es ROBUSTA sobre el dominio que def:bio_program declara (β ∈ [0.6, 0.85]): el valor en el corte se mueve de 1.21×10¹³ a 1.54×10¹³ bits/s, factor 1.28 — sigue siendo ~10¹³ en todo el rango biológico. La objeción proponía fijar β y reportar cinco cifras significativas a partir de un input de una.

Lo que sí queda pendiente, y es menor: eq:bio_info_rate escribe γ_peak donde debería escribir γ_min, porque para β<1 el máximo no es interior sino de frontera. Es corrección de símbolo, no de resultado.

**Resolución.** biology.ts::bioInformationRate sigue devolviendo null para β ≤ 1 —que es correcto para la fórmula tal como está escrita, con γ_peak— y BIO_INFO_RATE_PUBLISHED conserva la cifra como HIP. La corrección procedente es sustituir γ_peak por γ_min en el enunciado.

## D8 · γ_{1/2} decrece con β → 0, no «se realza superexponencialmente»

Status: **resolved** · impact: medium · kind: algebraic-error

- **Afirmación del paper** (Paper 2 App. E, thm:str_lifetime): γ_{1/2} = τ(ln 2)^{1/β} «superexponencialmente realzado cuando β → 0⁺: γ_{1/2} → τ·2^{1/β} → ∞»
- **Evaluación de la propia fórmula** (la misma eq:gamma_half): ln 2 ≈ 0.693 < 1  ⇒  (ln 2)^{1/β} → 0 cuando β → 0⁺  ⇒  γ_{1/2} → 0

**Análisis.** La fórmula del teorema es correcta; la lectura no. Como ln 2 < 1, elevarlo a 1/β → ∞ lo lleva a cero. Esto además es lo coherente con el resto del framework: el Teorema 6(ii) dice que para β < 1 la tasa diverge en γ → 0⁺, es decir, la decoherencia arranca antes, no después. El paso «τ(ln 2)^{1/β} → τ·2^{1/β}» invierte el signo del logaritmo. Numéricamente, a τ fijo: γ_{1/2}(β=0.5) = 0.480 τ, γ_{1/2}(β=1) = 0.693 τ, γ_{1/2}(β=2) = 0.833 τ — monótona CRECIENTE en β. El mismo error se propaga a la muerte súbita del entrelazamiento: γ_ESD = τ(ln 2)^{1/β} tiene idéntica estructura, luego la afirmación de eq:gamma_esd de que «para β < 1 la cola larga retrasa γ_ESD y aumenta la vida del entrelazamiento» está igualmente invertida (0.480 τ frente a 0.693 τ del caso markoviano, a τ fijo).

**Resolución.** sdf.ts::gammaHalf y observables.ts::gammaESD implementan la fórmula correcta. El simulador grafica γ_{1/2}(β) y γ_ESD(β) para que la monotonía real quede a la vista.

## D9 · La ruta de función filtro no puede producir β<1 (thm:nogo)

Status: **open** · impact: high · kind: formula-variant

- **Axioma 3 (≡ 2−α bajo la convención declarada)** (P1 §2.1 eq:noise_duality [DEF] · nota al pie de §2.4 · §6 eq:beta_alpha): β_SDF = 1 − α/2,  con β_Lindblad = 2 − α  y  β_SDF = β_Lindblad/2. Nótese que (2−α)/2 = 1−α/2 es IDENTIDAD EXACTA: no son dos exponentes, son uno.
- **Ruta gaussiana de función filtro** (P1 eq:noise_integral evaluada · P2 App. A v2 eq:gamma_power_law): Γ(t) = κ t^{1+α}  ⇒  β_Lindblad = 1 + α

**Análisis.** CORREGIDO tras refutación adversarial (2026-07-26). La caracterización previa —«tres exponentes incompatibles»— era FALSA: 2−α y 1−α/2 son la MISMA relación bajo la convención β_SDF = β_Lindblad/2 que la nota al pie de §2.4 declara literalmente. El conflicto es BINARIO, no ternario.

EL CONFLICTO REAL. Sustituyendo S(ω)=A/ω^α en el integral exacto de P1 (eq:noise_integral) y haciendo u=ωt sale Γ(t) = A·t^{1+α}·∫u^{−2−α}g(u)du: el exponente en t NO depende de la función filtro g. Verificado sobre 4 décadas para FID, eco de Hahn y CPMG-4: los tres dan idénticamente 1+α. Luego eq:phi_scaling de P1 (que afirma 2−α) sólo acierta en α=1/2.

PERO 1+α ≥ 1 PARA TODO α ≥ 0, y por tanto NUNCA puede producir β < 1, que es lo que reporta buena parte del corpus: las series IBM de §25 (eq:beta_fez, eq:beta_torino) y 37 de los 38 ringdowns en su ajuste individual. Instalar 1+α como «la ruta buena» contradice esos datos.

CORREGIDO 2026-09-29: β < 1 NO es un invariante del corpus. Esta entrada lo presentaba como «el invariante empírico más robusto»; esa afirmación está retirada en v2.2.0 (26_conclusion.tex: «is withdrawn»; ver SDF-D29). El corpus se parte: los estados localmente entrelazados reportan β≈1.1 (01_introduction.tex, sec:regimes). En la edición vigente la cifra de 650 circuitos en 2 backends acompaña a D+C=1 (26_conclusion.tex), y la invariancia de β<1 que iba con ella es lo retirado. Resto en la fuente: la caja «Status of Axiom 3 after Theorem thm:nogo» de 13_nogo_theorem.tex todavía llama a β<1 «the framework's most robust empirical invariant»; la retirada de §1 y §26 no llegó a ella.

Y sólo 1−α/2 recorre biyectivamente el dominio β ∈ (0,2] que exige el Axioma 2: 1+α y 2−α se salen en el 50 % del rango de α.

ESCAPATORIA CERRADA. La reparametrización γ(t) no salva la diferencia: para que β_SDF = 1−α/2 con β_L = 1+α haría falta dγ/dt ∝ t^{+0.43…+3}, mientras eq:noise_rate de P2 §7 exige dγ/dt ∝ t^{−α/2} — signos opuestos para todo α∈(0,2).

HALLAZGOS COLATERALES en A_derivations_v2.tex: (a) línea 407 escribe v(γ) ∝ γ^{(α−1)/2}, que produce S ∝ ω^{α−2} en vez de ω^{−α} — el signo correcto es γ^{(1−α)/2}, y con él la ruta TLF reproduce min(1+α,2), o sea CONFIRMA la ruta gaussiana y no 2−α; (b) eq:second_integral salta a t^{2−α} sin cálculo intermedio; (c) las líneas 537-557 son texto de borrador publicado tal cual («No, more simply:») y fijan la relación final por interpolación entre dos anclas declaradas por fiat.

ESTADO: el Axioma 3 ya está etiquetado [DEF]/AXIOM en §2.1 y en registry-p1.ts — que sea un postulado no es hallazgo. Lo que SÍ hay que corregir es el duplicado de §6 (eq:beta_alpha), etiquetado THM cuando enuncia el mismo axioma. Y hay que decidir: o se abandona la ruta de derivación y el Axioma 3 queda como postulado empírico puro, o se explica cómo una ruta que sólo produce β ≥ 1 sostiene los ajustes del corpus que dan β < 1.

━━━ ATAQUE 2026-08-16: LA ESTRUCTURA SE RESUELVE, EL VALOR NO ━━━

La pregunta estaba mal planteada. β<1 no hay que derivarlo del espectro del baño, porque hay un teorema que fija exactamente cuándo una exponencial estirada es una superposición de exponenciales, y la frontera cae justo en β = 1:
   Pollard (1946): exp(−x^β) es completamente monótona ⟺ 0 < β ≤ 1
   Bernstein: completamente monótona ⟺ transformada de Laplace de una medida POSITIVA
Luego β ≤ 1 es EXACTAMENTE la condición para que exista una densidad positiva de tasas.
Verificado numéricamente: la monotonía completa se conserva hasta n=6 para β ∈ {0.3, 0.5, 0.852, 1.0} y se rompe en n=4 (β=1.2) y n=3 (β=1.5, 1.679).

CONSECUENCIA: las dos rutas NO compiten, describen lados opuestos de esa frontera. 1+α ≥ 1 vive donde no hay densidad positiva de tasas; β<1 vive donde sí la hay. Pedirle a la ruta de función filtro que produzca β<1 es pedirle que cruce un límite matemático.

ORIGEN SUFICIENTE DE β<1: dispersión de tasas. Simulado con 60 canales exponenciales de tasas lognormales y ajuste KWW: σ_ln=0 → β=1.000 (exponencial pura); 0.3 → 0.950; 0.6 → 0.845; 0.9 → 0.730; 1.2 → 0.640; 1.5 → 0.560. No hace falta ningún espectro en ley de potencia.

CONTRASTE CON LIGO: 37 de 38 eventos tienen β<1 en su ajuste INDIVIDUAL, luego la dispersión es interna a cada ringdown (candidato estándar: sobretonos cuasinormales con ritmos de amortiguamiento distintos). β no correlaciona con el spin final (r = −0.092, t = −0.55, no significativo), así que el spin no es el proxy adecuado del contenido de sobretonos.

IMPLICACIÓN CONDICIONAL Y FALSABLE: si la forma KWW fuese exacta, la densidad de tasas sería la Lévy estable unilateral de índice β, con cola u^{−1−β}. Para β<1 el momento de primer orden DIVERGE: no existe tasa media, la distribución es libre de escala. Eso sería una afirmación sobre el sistema, no sobre el baño.
CORREGIDO 2026-09-29: un R² alto no certifica que la forma sea exacta (SDF-D43). Esta entrada decía «los ajustes dan R²>0.998»; en el catálogo de ringdowns (data/ligo_ringdown_38events.csv, columna r_squared) sólo 1 de 38 lo cumple (mediana 0.994977, mínimo 0.986521). Lo que contesta la bondad de ajuste allí es el χ²/dof por evento (sec:scales_d43), que no rechaza la forma sin probarla exacta; en hardware, a σ/C ≈ 0.011, la forma se rechaza (sec:p31_nofit). La condición del «si» queda sin establecer.

LO QUE NO RESUELVE: de dónde sale el valor concreto 1−α/2. Si β lo fija la anchura de la dispersión de tasas, debería depender de esa anchura y no de α. El Axioma 3 sigue sin derivación, pero cambia de naturaleza: pasa de ser una afirmación sobre el espectro del baño a una afirmación sobre la anchura de una distribución de tasas.

**Resolución.** rate-dispersion.ts implementa el criterio de Pollard–Bernstein (admitsPositiveRateDensity, firstMonotonicityViolation, classifyByDispersion) y expone la divergencia de momentos. noise.ts sigue exponiendo las dos rutas por separado. La entrada de §6 debe reetiquetarse de THM a AXIOM. Estado: abierta, como en el apéndice A de v2.2.0 (tab:register, D9 · O · high): la estructura se entiende (frontera de Pollard–Bernstein en β = 1), el valor 1−α/2 sigue sin derivación. No es el código P, reservado a SDF-D43.

## D10 · El régimen «revival» queda fuera del dominio del Axioma 2

Status: **resolved** · impact: medium · kind: domain-mismatch

- **Tabla de clasificación** (Paper 1 §6 tab:classification): α > 2  ⇒  β < 0  ⇒  régimen «revival»
- **Axioma 2** (Paper 1 §2, eq:ode): β ∈ (0, 2]

**Análisis.** Con β < 0, (γ/τ)^β → ∞ cuando γ → 0⁺, luego D(0⁺) = L y se viola el Axioma 1(i) (D(0) = 0). El propio §5 lo reconoce («el ajuste estirado falla para estos estados»). El revival no es un tercer valor de β sino un fenómeno del mapeo γ(t), como sí describe el Apéndice E del Paper 2.

**Resolución.** sdf.ts::assertParams rechaza β fuera de (0,2] con un mensaje que explica exactamente esto, en vez de devolver NaN.

## D11 · n* = β₀^{1/ξ} da 1.85 qubits, no 2.6

Status: **resolved** · impact: high · kind: algebraic-error

- **Valor citado** (Paper 1 §7.5 eq:n_star): n* = β₀^{1/ξ} = 1.679^{1/0.844} ≈ 2.6 qubits
- **Evaluación de la propia fórmula** (con los β₀ y ξ publicados en el mismo §7.2): 1.679^{1/0.844} = e^{0.5183/0.844} = e^{0.6141} = 1.8478

**Análisis.** β₀ = 1.679 y ξ = 0.844 son correctos: reproducen la Tabla tab:beta_n a <3 % en los seis valores de n. La fórmula n* = β₀^{1/ξ} también es correcta (es la solución de β(n) = 1). Pero su evaluación da 1.848, no 2.6. Para llegar a 2.6 haría falta ξ = 0.542 o β₀ = 2.240, ninguno de los cuales es el publicado. Consecuencia: la frase «la frontera cuántico-clásica ocurre en torno a n ≈ 3 qubits» pasa a ser n ≈ 2, y la coincidencia que el §7.5 destaca con n_crit ≈ 2.5 (que viene del ajuste independiente de L(n), no de β(n)) se deshace.

**Resolución.** scaling.ts::nStar calcula la fórmula tal cual, devolviendo 1.848. La auto-validación (validate.ts) declara explícitamente el desacuerdo con el 2.6 citado en vez de ajustar la tolerancia para taparlo.

## D12 · La significancia de LIGO no sale de sus propios β y σ_β

Status: **invalidated** · impact: high · kind: algebraic-error

- **Valor citado** (Paper 1 §11.1, tras eq:beta_ligo): (1 − β_LIGO)/σ_β = 13.8 σ  con  β = 0.931 ± 0.003
- **Evaluación de la propia identidad** (los mismos dos números): (1 − 0.931)/0.003 = 0.069/0.003 = 23.0 σ

**Análisis.** La identidad escrita no evalúa al número reportado: para dar 13.8σ haría falta σ_β = 0.005, no 0.003. El desacuerdo va en dirección conservadora — el paper reporta MENOS significancia de la que su propia aritmética produce.

RECÁLCULO DESDE LOS DATOS PUBLICADOS. Promediando los 38 valores de β de data/ligo_ringdown_38events.csv con pesos 1/σ_i² se obtiene β = 0.93113 ± 0.0033, y de ahí (1−β)/σ = 20.9σ. Es decir: el β y el σ_β publicados SÍ se reproducen desde el CSV (0.931 ± 0.003), y también sale el 20.9σ, que es la significancia con el error interno SIN escalar (la que citaba entonces el CLAUDE.md; superada, ver la resolución y SDF-D26). Lo único que no sale de ningún camino es el 13.8σ del §11. La media simple da β = 0.9315 con desviación típica 0.035, que tampoco produce 13.8σ.

Tensión relacionada en el sector cuántico: el paper usa σ_β(IBM) = 0.028 (→ 5.29σ, consistente con el «5.2σ» citado), pero data/cross_platform_validation.csv registra sigma_beta = 0.017 para la misma medida (→ 8.7σ). Los dos números conviven en el mismo repositorio de publicación.

**Resolución.** gravity.ts::sigmaFromUnity implementa la identidad literal. La pestaña de Validación recalcula la media ponderada desde el CSV y muestra las significancias con σ_β publicado y con el σ interno recalculado, junto al 13.8σ citado: la discrepancia está en el texto del paper, no en los datos.

[2026-09-29] La cifra que fija el paper es 12.5σ, y es la que cierra esta entrada (apéndice A de v2.2.0, tab:register, D12 · R · high: «12.5σ with PDG scaling, not 13.8σ»). Los 38 β no son compatibles con un valor único (χ² = 103.05 con 37 g.l., χ²/ν = 2.785), así que el error interno 0.00330 se escala por la razón de Birge √(χ²/ν) = 1.669 hasta 0.00551, y (1 − 0.93113)/0.00551 = 12.5σ; el error de la media poblacional (s/√n, con la desviación típica de población s = 0.0345) da 12.3σ por una ruta independiente (15_errata.tex, err:ligo y tab:ligo_scaled; 22_gravitational.tex). El 13.8σ y el 20.9σ quedan los dos superados. En el núcleo: ringdown.ts::combineCatalog calcula las dos (zFromOne escalada, zFromOneInternal sin escalar) y LIGO_REFERENCE fija las publicadas.

[2026-12-21] Estado resuelta → invalidada: los 38 ajustes de ligo_ringdown_38events.csv son datos SIMULADOS (SDF-D49); la significancia no tiene contenido observacional en ninguna de sus versiones.

## D13 · τ_P = ℏ/(2E_P) sobra un factor 2 — la identidad exacta es τ_P = ℏ/E_P

Status: **resolved** · impact: low · kind: algebraic-error

- **Paso intermedio del paper** (Paper 1 §2b, derivación de eq:tau_lambda): τ_min = ℏ/(2E_b);  «At Planck scale (Λ = 1), τ_P = ℏ/(2E_P)»
- **Identidad exacta** (definición de las unidades de Planck): τ_P·E_P = √(ℏG/c⁵)·√(ℏc⁵/G) = ℏ  ⇒  τ_P = ℏ/E_P

**Análisis.** Numéricamente: ℏ/(2E_P) = 2.6956×10⁻⁴⁴ s frente a τ_P = 5.3912×10⁻⁴⁴ s. El cociente es exactamente 2.000000.

La CONCLUSIÓN sobrevive: el paper dice «after cancellation of the common factor of 2», y en efecto el 2 se cancela en el cociente τ_min/τ_P = E_P/E_b = 1/Λ sea cual sea el prefactor. Lo que falla es el paso intermedio.

Y hay un premio por corregirlo: con τ_P·E_P = ℏ y ℓ_P·E_P = ℏc (ambas exactas), la jerarquía colapsa a dos identidades cerradas —τ(Λ) = ℏ/E y ℓ(Λ) = ℏc/E = c·τ(Λ)— de modo que para E = mc² se obtiene ℓ(Λ) = ℏ/(mc) = λ̄_C, la longitud de onda Compton reducida, con residuo relativo 0 a precisión de máquina. La escala espacial de la jerarquía Λ ES la Compton.

**Resolución.** pairs.ts::hierarchyGeometryIdentity calcula ambas rutas y devuelve el residuo, que es 0. La derivación con el factor 2 no se implementa porque es falsa; la conclusión sí, porque es correcta.

## D14 · El punto fijo de la condensación de información no existe para ninguna curva SDF

Status: **open** · impact: high · kind: domain-mismatch

- **Condiciones exigidas** (Paper 1 §11, eq:condensation (def:info_condensation)): dD_f/dγ|_{γ*} = 0   Y   d²D_f/dγ²|_{γ*} > 0   (estabilidad)
- **Lo que garantizan los teoremas del §2** (Teorema 2(iii) y Teorema 2(v)): dD/dγ > 0 estricto ∀γ>0;  d²D/dγ² < 0 ∀γ para β ≤ 1

**Análisis.** Las dos primeras condiciones de eq:condensation son mutuamente incompatibles con el propio Teorema 2. La tasa R(γ) es estrictamente positiva en todo el dominio, así que no hay punto fijo interior; sólo se anula asintóticamente en γ→∞, donde además la curvatura tiende a 0 por abajo, no por arriba.

Barrido numérico sobre γ ∈ (0, 200τ] con 200 000 muestras: 0 puntos satisfacen ambas condiciones, para β ∈ {0.5, 0.852, 1, 1.5}. El mínimo de |dD/dγ| alcanzado es 2.55×10⁻⁸ (β=0.5) y 1.38×10⁻⁸⁷ (β=1) — decae hacia cero pero nunca lo toca.

LO QUE SÍ SOBREVIVE: la tercera condición, N(ρ*) < N(ρ₁)+N(ρ₂), que es puramente informacional y no dinámica. Un Kerr tiene N = 3 (M, J, Q) frente a los muchos parámetros de sus progenitores. Esa reducción de complejidad es real y es el único germen formal que el corpus ofrece para una «tendencia de la información a agruparse».

**Resolución.** emergence.ts::condensationCheck ejecuta el barrido y reporta 0 puntos. ::condensationBalance implementa sólo la condición de complejidad, que es la que se sostiene. ::nodeHierarchy construye sobre ella y declara en su propio `caveat` que no hay dinámica SDF detrás.

## D15 · AX5 (bidireccionalidad) contradice el atractor único del §12

Status: **open** · impact: high · kind: formula-variant

- **AX5** (publication_phase27/INFORMATION_CONSERVATION_FORMAL_DERIVATION.md §1.1): Transiciones Q→C y C→Q ambas permitidas
- **Teorema del anti-proceso** (Paper 1 §12, thm:anti_process y §12.3): El flujo es unidireccional: sin puntos fijos en el interior del símplex (D,C); el único atractor es (D,C) = (1,0). Los revivals son ralentizaciones, no reversiones.

**Análisis.** Si C→Q está permitida como transición física (AX5), el flujo no puede ser unidireccional ni el atractor único. Si el atractor es único y global (§12), AX5 no puede cumplirse salvo como fluctuación transitoria sin peso en el límite.

La resolución que el corpus insinúa —pero no formaliza— es que la unidireccionalidad es en γ y la bidireccionalidad en t, aprovechando que γ(t) puede ser no monótona (eq:gamma_of_t). Pero AX5 está enunciada sin esa distinción, y el §12 tampoco la invoca al afirmar el atractor.

La tensión importa para el agujero negro: la resolución de la paradoja de Hawking en §8.2 de la derivación formal se apoya explícitamente en AX5 («en un BH la transición es C→Q, inversa»).

**Resolución.** emergence.ts::AXIOMS enuncia AX5 con la nota de tensión, y ::attractorStructure devuelve el conflicto explícito en vez de presentar una sola de las dos lecturas.

## D16 · Cuatro definiciones distintas de D(γ) conviven en el corpus

Status: **resolved** · impact: high · kind: convention

- **Infidelidad** (Paper 1 Ap. F · Paper 2 eq:fidelity_infidelity): D = 1 − F(ρ, ρ₀)
- **Entropía lineal** (INFORMATION_CONSERVATION_FORMAL_DERIVATION.md §2.2): D ≡ 1 − Tr[ρ²]
- **Módulo de Bloch cuadrático** (Paper 2 eq:D_from_bloch): D = (1 − |r⃗|²)/2
- **Mezcla despolarizante** (Paper 2 eq:bloch_decay): D = L(1 − |r⃗|)

**Análisis.** Las cuatro coinciden en γ = 0 (D = 0) y todas crecen monótonamente, pero difieren en el cuerpo de la curva. Para un qubit con |r⃗| = 0.6 dan respectivamente 0.200, 0.320, 0.320 y 0.400: una dispersión del 100 % entre la menor y la mayor.

Esto agrava SDF-D2 y SDF-D3: las tres expresiones de la entropía y las dos parametrizaciones de Bloch son consecuencia de que la magnitud primaria no está fijada. Cualquier comparación entre un número del Paper 1 y uno del Paper 2 debería declarar qué D usa cada uno.

Nota: la definición por entropía lineal (1 − Tr[ρ²]) y la de Bloch cuadrática coinciden exactamente, porque Tr[ρ²] = (1+|r⃗|²)/2 para un qubit. Son dos escrituras de lo mismo, así que las definiciones realmente independientes son tres, no cuatro.

**Resolución.** emergence.ts::D_DEFINITIONS y ::compareDDefinitions evalúan las cuatro sobre el mismo estado y devuelven la dispersión, para que la elección sea explícita en cada comparación.

## D17 · THM-5: la curvatura de I_Q es negativa para β<1, no positiva

Status: **invalidated** · impact: medium · kind: algebraic-error

- **Afirmación del teorema** (publication_phase27/INFORMATION_CONSERVATION_FORMAL_DERIVATION.md §4.3, THM-5): Para β < 1 existe backflow caracterizado por d²I_Q/dγ² > 0 en ciertos intervalos de γ
- **Evaluación analítica** (las propias definiciones I_Q = −ln C y AX1, con L = 1): I_Q = −ln(e^{−(γ/τ)^β}) = (γ/τ)^β  ⇒  d²I_Q/dγ² = β(β−1)(γ/τ)^{β−2}/τ² < 0  ∀γ>0 si β<1

**Análisis.** Con L = 1 la cadena es cerrada y no deja margen: C(γ) = e^{−(γ/τ)^β}, luego I_Q = −ln C es EXACTAMENTE (γ/τ)^β. Derivando dos veces, el factor β(β−1) es negativo para todo β ∈ (0,1), y (γ/τ)^{β−2} es positivo, así que la curvatura es estrictamente negativa en todo el dominio: I_Q es CÓNCAVA en el régimen estirado, no convexa.

Barrido numérico sobre L ∈ {1, 0.9, 0.7, 0.5} × β ∈ {0.3, 0.5, 0.852}, γ ∈ (0, 60]: cero puntos con d²I_Q/dγ² > 0 en 11 de las 12 combinaciones. La duodécima (L=1, β=0.852) da 17 puntos aparentes en γ ≈ 59.9, pero ahí C = e^{−32.4} ≈ 8×10⁻¹⁵ y el cociente (R²+CR')/C² sufre cancelación catastrófica: el valor analítico en ese punto es −1.09×10⁻³, no +7×10⁻⁴.

El backflow SÍ existe para β<1 —lo sostienen la medida BLP (eq:backflow_criterion) y el cambio de signatura entrópica del §2b— pero ESTA caracterización concreta está invertida. Es el mismo patrón que SDF-D8 y SDF-D14: el álgebra dice lo contrario que la prosa.

**Resolución.** emergence.ts::iqAcceleration implementa la fórmula correcta y devuelve el valor negativo que toca. El criterio de backflow utilizable es el BLP, no éste. La identidad exacta I_Q = (γ/τ)^β se registra aparte como resultado propio, porque es limpia y útil.

## D18 · El modo espectral de 18 kHz no se sostiene sobre sus propios datos

Status: **open** · impact: high · kind: data-mismatch

- **Afirmación del paper** (Paper 1 §10.1 (sections/10_emergence.tex) · Paper 2 §8): Pico dominante f = 18 kHz · SNR > 47 · detectado en 6/6 sistemas · τ_qp ≈ 55 µs · E ≈ 0.075 neV · «universal_mode: true»
- **Análisis del 18-Ene-2026** (output/phase26e_emergence/PHASE26E_EMERGENCE_SIGNATURES.json): peak_frequency_MHz = 0.0182 · SNR por n = {20.5, 5.8, 3.5, 7.4, 41.2, 47.2} · lag-1 ∈ [0.91, 0.99] · high_persistence = true
- **Análisis del 19-Ene-2026, mismo experimento** (output/phase26e_emergence/BETA_SPECTRAL_ANALYSIS.json + CORRELATION_MEMORY_ANALYSIS.json): SNR máximo = 11.81 · sólo 5 sistemas con pico (falta n=5) · f ∈ [0.0180, 0.0251] · lag-1 ∈ [−0.07, 0.62] · is_non_markovian = FALSE · n_high_persistence = 0

**Análisis.** Es la primera discrepancia en la que el DATO CRUDO contradice al texto; las anteriores eran álgebra del corpus contra sí misma.

1) EL PICO CAE BAJO SU PROPIO LÍMITE DE RESOLUCIÓN. El período implicado (54.95 µs) es 1.110× la ventana de retardos del experimento multiestado (0.5–50 µs, span 49.5 µs). La mínima frecuencia distinguible de cero en esa ventana es 1/49.5 µs = 20.2 kHz, y el pico reportado es 18.2 kHz: está POR DEBAJO. Un «pico» cuyo período es la ventana de observación es la firma genérica de la componente de tendencia del residuo, no un modo físico.

2) LA SERIE TRANSFORMADA NO TIENE EJE TEMPORAL. Las frecuencias de BETA_SPECTRAL_ANALYSIS.json proceden de β(n) para n = 3…8: seis puntos cuyo eje son QUBITS, no microsegundos. Convertir una frecuencia en ciclos-por-qubit a kHz exige suponer un espaciado de 1 µs que ahí no existe. Además, una FFT de 6 puntos tiene ancho de bin 1/6 = 0.167, y las frecuencias reportadas (0.018–0.025) están 6.7× por debajo: sólo pueden salir de zero-padding, que interpola el espectro pero NO añade resolución.

3) DOS ANÁLISIS INCOMPATIBLES CON UN DÍA DE DIFERENCIA. SNR máximo 47.19 frente a 11.81 (factor 4.0). Autocorrelación lag-1 en [0.91, 0.99] con «high_persistence: true» frente a [−0.07, 0.62] con «is_non_markovian: false» y «n_high_persistence: 0». Son conclusiones OPUESTAS sobre la misma magnitud del mismo experimento. El §10 cita la favorable.

4) «SNR > 47» ES EL MÁXIMO, NO EL TÍPICO. Los seis valores del 18-Ene son 20.5, 5.8, 3.5, 7.4, 41.2, 47.2; la mediana es 13.96. Y el análisis del 19-Ene ni siquiera encuentra pico en n=5, con lo que «6/6» pasa a 5.

5) «MODO UNIVERSAL» CON 39.1 % DE DISPERSIÓN. Las frecuencias van de 0.0180 a 0.0251 entre valores de n.

6) EL RATIO ÁUREO USA OTRO RESIDUO. BETA_SPECTRAL_ANALYSIS.json da ratio_pm = 1.3485, a −14.7 % de √(5/2). eq:golden cita 1.5823, a +0.076 %. Son conjuntos de residuos distintos (β(n) frente a δD) y el paper no declara cuál usa.

LO QUE SÍ SOBREVIVE: los residuos son genuinamente no gaussianos (skew 0.638, kurtosis 0.247) y la asimetría entre exceso de colapso (Σ⁺ = 0.788) y resistencia (Σ⁻ = −0.584) es real. Los datos de hardware son auténticos (job d5n3jdk8d8hc73ch98i0, 175/175 circuitos, 4096 shots). La premisa de que el ruido tiene estructura está sostenida; lo que no se sostiene es el modo a 18 kHz.

**Resolución.** data-audit.ts implementa la auditoría de forma ejecutable y reproducible: auditSpectralPeak() es un primitivo genérico (Rayleigh, Nyquist, ancho de bin) reutilizable para cualquier afirmación de «hemos detectado un modo a f», y auditP26E() corre el caso completo. P26E_SURVIVES separa explícitamente lo que aguanta de lo que no, para no tirar el dato bueno con la interpretación mala. RECOMENDACIÓN: retirar del §10 el modo a 18 kHz, la cifra «SNR > 47», el «6/6» y la no-markovianidad inferida de la autocorrelación; conservar la no-gaussianidad de los residuos y la asimetría Σ⁺/Σ⁻, que son medibles y reproducibles.

## D19 · La densidad de acoplo de los TLF tiene el exponente con el signo cambiado

Status: **resolved** · impact: high · kind: algebraic-error

- **Lo que escribe el paper** (P2 App. A v2, A_derivations_v2.tex línea 407): v(γ) ∝ γ^{(α−1)/2}  «required to produce S(ω) ∝ 1/ω^α»
- **Lo que produce esa densidad** (integración del ensemble de lorentzianas con n(γ) ∝ γ⁻¹): S(ω) ∝ ω^{α−2},  no ω^{−α}

**Análisis.** Con n(γ) ∝ γ⁻¹ y v(γ)² ∝ γ^{α−1}, el ensemble de lorentzianas da S(ω) ∝ ω^{α−2}. Verificado numéricamente con 200 000 nodos sobre γ ∈ [10⁻⁴, 10⁴]: para α = 0.5 la densidad del paper produce S ∝ ω^{−1.4973} cuando pretende ω^{−0.5}; para α = 1.5 produce ω^{−0.5086} cuando pretende ω^{−1.5}. Los exponentes salen INTERCAMBIADOS. Sólo coincide en α = 1, donde α−1 = 1−α = 0.

El exponente correcto es v(γ) ∝ γ^{(1−α)/2}, que da S ∝ ω^{−α} exacto: verificado −0.5086 para α=0.5 y −1.4973 para α=1.5.

CONSECUENCIA GRAVE: con la densidad corregida, la ruta TLF reproduce Γ(t) ∝ min(t^{1+α}, t²) —es decir, CONFIRMA la ruta gaussiana— y deja el β_Lindblad = 2−α del paper sin ninguna derivación microscópica que lo sostenga. La corrección de un signo cambia de bando la única derivación independiente que el corpus ofrecía. Enlaza directamente con SDF-D9.

**Resolución.** Corrección mecánica en el .tex: γ^{(α−1)/2} → γ^{(1−α)/2}. Pero antes hay que decidir D9, porque al corregirlo la ruta TLF deja de apoyar 2−α.

## D20 · thm:basic no declara la hipótesis β > 0 que necesita

Status: **resolved** · impact: medium · kind: domain-mismatch

- **Enunciado del teorema** (P1 §2, thm:basic (02_mathematical_framework.tex:142-152)): (i) D(0)=0 · (ii) lím_{γ→∞} D = L · (iii) ∂D/∂γ > 0 ∀γ>0 · (iv) D ∈ C^∞ · (v) cóncava para β≤1
- **Lo que el propio corpus publica como régimen** (P1 §6, tab:classification): fila literal: «α > 2 | β < 0 | Revival | Information backflow»

**Análisis.** El Teorema 2 se enuncia sin restringir β, pero tab:classification puebla β < 0 explícitamente como régimen. Con β < 0 fallan TRES de las cinco propiedades. Verificado con L = 0.9, τ = 1:
  · (ii) lím D = 5.503×10⁻² para β = −0.1 y 9.0×10⁻⁷ para β = −0.5, cuando el teorema exige L = 0.9. El atractor pasa a ser (D,C) → (0,1), el OPUESTO EXACTO del (1,0) que el §12 declara único.
  · (iii) dD/dγ es NEGATIVA: −2.2×10⁻² y −1.1×10⁻¹ en γ = 1.5.
  · (i) D(0.001) = 0.7776 para β = −0.1, cuando el axioma exige D(0) = 0.

Esto no es una discrepancia con el dato sino un enunciado incompleto: el teorema es correcto en su dominio y el dominio no está escrito. Y la omisión importa porque el Teorema 2(iii) se usa como pilar en el §11 (def:info_condensation) y en el §12 (atractor único), y en ambos sitios habría que declarar β > 0 para que el argumento cierre.

**Resolución.** sdf.ts::assertParams ya rechaza β ∉ (0,2] con un mensaje que explica exactamente esto, así que el núcleo nunca opera fuera del dominio. La corrección procedente en el .tex es añadir «β > 0» a la hipótesis de thm:basic, y resolver tab:classification (enlaza con SDF-D10).

## D21 · I_Q se calcula con D absoluto, pero el invariante vive en D/L

Status: **open** · impact: medium · kind: convention

- **Implementado según el §9** (P1 §9 eq:accessible_info · information.ts::accessibleInformationSec9): I_Q(γ) = −ln(1 − D(γ))
- **Identidad exacta de la propia SDF** (P1 §2 eq:sdf_master, despejando el argumento reducido): (γ/τ)^β = −ln(1 − D/L)

**Análisis.** Las dos coinciden sólo si L = 1. Para L ≠ 1 divergen, y la divergencia rompe una identidad exacta: el umbral I_Q = ln 2 ⟺ D/L = 1/2 ⟺ γ_ESD (con C₀ = 1) es invariante en β, τ y L con residuo 0.000e+00 sobre 5β × 3τ × 3L, pero sólo si I_Q se mide sobre D/L.
Contraste numérico en γ_ESD con β = 0.852:
  · L = 1.00 → −ln(1−D) = 0.693147181 = −ln(1−D/L)  ✓
  · L = 0.75 → −ln(1−D) = 0.470003629 vs 0.693147181  (Δ = 2.231×10⁻¹)
  · L = 0.50 → −ln(1−D) = 0.287682072 vs 0.693147181  (Δ = 4.055×10⁻¹)
Es la misma familia que SDF-D16 (cuál es la cantidad primaria): aquí el problema no es qué mide D sino sobre qué se normaliza al convertirlo en información.

**Resolución.** information.ts expone bitThreshold() y accessibleInformationReduced(), que operan sobre D/L y reproducen el invariante para todo L. accessibleInformationSec9 se conserva sin tocar porque es la forma literal del §9: se exponen las dos, no se elige en silencio.

[2026-09-29] Impacto alto → medio, alineado con el apéndice A de v2.2.0 (tab:register, D21 · O · medium). Estado sin cambios: abierta.

## D22 · La compensación de dos sistemas es una tautología, no una ley

Status: **open** · impact: low · kind: algebraic-error

- **Presentado como compensación materia–antimateria** (P1 §12 thm:anti_process · pairs.ts::compensatedInformation): D(γ) + C̄(γ) = 1
- **Lo que la expresión es al sustituir** (misma función, con parámetros CPT-simétricos (τ = τ̄, β = β̄, L = L̄)): D + (1 − D) = 1  —  idénticamente, para todo γ

**Análisis.** Bajo simetría CPT la identidad es x + (1 − x) = 1: verificada como exactamente 1.0 en 59 puntos × 3 valores de β, porque no puede ser otra cosa. Es D + C = 1 reetiquetado, no una ley de transferencia entre dos sistemas.
No existe término de interacción entre sistemas en NINGÚN punto del framework: las dos trayectorias se calculan de forma independiente y luego se suman.
Con ruptura CPT (β ≠ β̄) el residuo sí es no nulo —hasta 9.1×10⁻² para β̄ = 1.2— pero eso son dos sistemas independientes divergiendo, no una transferencia.
AVISO METODOLÓGICO: el residuo se anula en γ = τ para CUALQUIER par (β, β̄), porque (γ/τ)^β = 1^β = 1. Evaluar la ruptura CPT en γ = τ da siempre cero y no prueba nada.

**Resolución.** compensatedInformation devuelve `cptSymmetric` para que quien la use sepa que en ese caso la suma es tautológica. Cualquier afirmación de transferencia de entropía entre sistemas exige un término de acoplo que hoy no está en el corpus: sería obra nueva, no un corolario.

[2026-09-29] Impacto alto → bajo, alineado con el apéndice A de v2.2.0 (tab:register, D22 · O · low). Estado sin cambios: abierta.

## D23 · El dominio biológico declarado no solapa con los datos de difusión del propio §2c

Status: **resolved** · impact: high · kind: data-mismatch

- **Dominio declarado del programa biológico** (P1 §2c eq:bio_program · biology.ts::BIO_PROGRAM_DOMAIN): β_bio ∈ [0.60, 0.85], centrado en β₀ ≈ 0.68
- **β derivado de los 5 sistemas medidos de la misma sección** (P1 §2c tab:anomalous_bio, vía thm:diff_deco (β = α_diff/2)): β ∈ [0.160, 0.330], media 0.224

**Análisis.** Ambas cifras son del MISMO apartado y no solapan. Separación de 0.270 entre el máximo medido (0.330) y el mínimo declarado (0.600):
  · ARN polimerasa E. coli (Golding & Cox 2006)  α=0.39 → β=0.195
  · Loci cromosómicos bacterianos (Weber 2010)   α=0.39 → β=0.195
  · Receptores de membrana (Weigel 2011)         α=0.66 → β=0.330
  · Telómeros nucleares (Bronstein 2009)         α=0.32 → β=0.160
  · Gránulos de insulina (Tabei 2013)            α=0.48 → β=0.240
Es la consecuencia numérica de SDF-D6 (α_diff vs α espectral comparten letra sin ser lo mismo): las tres rutas a β dan valores incompatibles para el mismo sistema.
La ruta β(n) agrava el cuadro: exige n = 6.9–16.2 para reproducir el β medido, en sistemas con ~10²⁰ constituyentes. La ley β(n) no describe la complejidad biológica.
Impacto cuantificado: la elección de ruta cambia la capacidad (1−β)L/e por factor 5.17.

**Resolución.** RESUELTA 2026-08-16 al cerrar SDF-D6. El dominio declarado era correcto; lo que falla es thm:diff_deco. Bajo GLE + FDT de 2a especie, alpha = 1 - alpha_diff y por tanto beta = (1 + alpha_diff)/2, no alpha_diff/2. Con esa forma los CINCO sistemas caen dentro de [0.60, 0.85], con media 0.7240 frente a beta0 = 0.68 +- 0.06 (0.73 sigma). biology.ts::betaFromDiffusionGLE implementa la forma corregida y conserva la publicada al lado, sin sustituirla en silencio.

## D24 · §2b declara σ como entropía de von Neumann y la calcula como H₂(D)

Status: **resolved** · impact: medium · kind: convention

- **Declaración de la coordenada entrópica** (P1 §2b eq:sdf_coords (02b_information_geometry.tex:229-231)): σ = S(ρ(γ)) — «the von Neumann entropy»
- **Lo que se usa en la demostración** (P1 §2b, prueba de thm:entropic_signature (02b:313-314)): σ(γ) = H₂(D(γ))

**Análisis.** H₂(D) es la entropía de von Neumann exacta de ρ = diag(1−D, D) —autovalores {1−D, D}—, es decir tratando D como POBLACIÓN. La descomposición despolarizante del propio corpus (eq:rho_decomp, p = D/L) tiene autovalores {1−p/2, p/2} y por tanto S = H₂(D/2L).
Las dos coinciden sólo en D = 0. Difieren por factor exactamente 2 en la infidelidad (1−F = D frente a 1−F = D/2), que es la misma discrepancia ×2 de SDF-D16.
Barrido de monotonía sobre 200.000 puntos: de las seis expresiones en juego (las tres publicadas, las dos von Neumann reales de defasaje y despolarización, y H₂(D)), CINCO son monótonas crecientes con 0 descensos. Sólo H₂(D) no lo es: 99.998 descensos, con máximo en D = 1/2 y S → 0 cuando D → 1, lo que afirma que el estado completamente decoherido es PURO —incompatible con D + C = 1 con C = 0.
CONSECUENCIA sobre thm:entropic_signature: bajo σ = H₂(D/2L) y β < 1, d²σ/dγ² < 0 en TODO el dominio (0 excepciones sobre 7β × 20.000γ), porque H₂′(D/2L) > 0 siempre y R′ < 0 siempre. La signatura no CAMBIA: es permanente, y el criterio deja de definir una frontera cuántico-clásica. γ_QC sólo existe bajo la lectura de población.

**Resolución.** Se fija la lectura T2 (D = infidelidad, σ = H₂(D/2L)) como canónica —ver DECISION_RECORD de 2026-08-16— por cinco razones convergentes, y se conserva entropyQubitP1Sec2 y el resto de variantes expuestas. La consecuencia (γ_QC y el cambio de signatura no sobreviven para β<1) queda registrada, no silenciada.

[2026-09-29] Estado abierta → resuelta e impacto alto → medio, alineados con el apéndice A de v2.2.0 (tab:register, D24 · R · medium, «quantified at one bit»): se resuelve por cuantificación, no porque la discrepancia desaparezca (07d_entropies_and_work.tex, sub:h2_not_vn). Bajo defasaje puro max|H₂(D) − S_vN| = 0.0000, por simetría de H₂ y no por física; bajo amortiguamiento de amplitud el máximo es 0.6931 nats, un bit entero, y en u = 1 el estado es puro (S_vN = 0) donde el marco reporta H₂(D) = ln 2, su máximo. La lectura de H₂(D) como entropía se retira allí donde se mueven poblaciones.

## D25 · La expansión de la entropía de n qubits está escrita al revés

Status: **open** · impact: low · kind: algebraic-error

- **Publicada** (P2 App. E eq:entropy_n_qubit): S(ρ) ≈ n·D(γ)·ln2 + O(D lnD)
- **Comportamiento dominante real cuando D → 0** (derivado aquí de la entropía exacta S = H₂(D/2L)): S = −(D/2)·ln(D/2) + O(D)

**Análisis.** El término presentado como corrección DOMINA al presentado como principal. Como |D lnD| / D = |lnD| → ∞ cuando D → 0, el O(D lnD) crece sin cota frente al término lineal: la expansión está ordenada al revés.

Contraste con la entropía exacta para n = 1 (S = H₂(D/2)):
   D=10⁻¹ → exacta 0.198515, lineal 0.069315, razón 2.86
   D=10⁻² → exacta 0.031479, lineal 0.006931, razón 4.54
   D=10⁻⁴ → exacta 5.4517×10⁻⁴, lineal 6.9315×10⁻⁵, razón 7.87
   D=10⁻⁶ → exacta 7.7543×10⁻⁶, lineal 6.9315×10⁻⁷, razón 11.19
La razón DIVERGE en vez de tender a 1, que es lo que exigiría una expansión correcta en su propio régimen declarado (D ≪ L).

El término dominante correcto sí converge: exacta / [−(D/2)ln(D/2)] da 1.188 en D=10⁻², 1.101 en 10⁻⁴, 1.069 en 10⁻⁶ y 1.052 en 10⁻⁸ — tiende a 1.

La forma lineal no es el comportamiento dominante de NINGUNA de las dos lecturas de D (población o infidelidad), porque en ambas H₂′(x) → ∞ cuando x → 0. El mismo defecto afecta a S_eff = k_B·N·D del documento de derivación formal.

**Resolución.** information.ts::entropyNQubitLinear implementa la forma publicada y su docstring ya declara «válida sólo para D ≪ L»; la corrección procedente es que en ese régimen es precisamente donde falla. Se conservan ambas expuestas y se marca la ecuación como de convenio ambiguo en d-convention.ts. La corrección en el .tex es reescribir la expansión con el término logarítmico primero.

[2026-09-29] Impacto medio → bajo, alineado con el apéndice A de v2.2.0 (tab:register, D25 · O · low). Estado sin cambios: abierta.

## D26 · β no es universal entre eventos: el catálogo rechaza un valor único

Status: **invalidated** · impact: high · kind: data-mismatch

- **Presentación en el corpus** (P1 §11 · CLAUDE.md §6.4): LIGO β = 0.931 ± 0.003, citado como valor del conjunto
- **Lo que dice el catálogo de 38 eventos** (sdf-decoherence-paper/data/ligo_ringdown_38events.csv): χ² = 103.05 con 37 g.l. ⇒ χ²/dof = 2.785

**Análisis.** Los 38 β individuales NO son compatibles con un valor único. La desviación típica observada es 0.0345 frente a un error típico declarado de 0.0205: hay dispersión INTRÍNSECA estimada en 0.0277, por encima del error de medida.

La forma KWW puede seguir siendo universal —eso no se discute— pero β no es una constante del conjunto: varía de evento a evento, con rango [0.8298, 1.0012].

CONSECUENCIA SOBRE LA SIGNIFICANCIA. Cuando χ²/dof > 1 la prescripción estándar (PDG) es escalar el error del promedio por S = √(χ²/dof) = 1.6689:
   σ_interno  = 0.00330  →  (1−β)/σ = 20.9σ
   σ_escalado = 0.00551  →  (1−β)/σ = 12.5σ
   vía error de la media poblacional (sd/√n) → 12.3σ  [ruta independiente, concuerda]

Esto CORRIGE el erratum err:ligo de esta misma auditoría, que reportaba 20.9σ sin aplicar la escala. La conclusión cualitativa no cambia —β<1 con enorme significancia— pero la cifra sí. Nótese que el 13.8σ publicado en §11, aunque no se deriva de los inputs declarados, queda MÁS CERCA del valor correcto que la corrección de 20.9σ.

**Resolución.** rate-dispersion.ts::weightedMeanScaled calcula media, χ²/dof, factor de escala PDG y error escalado, y marca `consistentWithSingleValue`. La corrección procedente en el .tex es reportar 12.5σ con la escala declarada, y presentar β como parámetro dependiente de la fuente en vez de como constante del conjunto.

[2026-12-21] Estado abierta → invalidada: los 38 ajustes de ligo_ringdown_38events.csv son datos SIMULADOS (SDF-D49); la dispersión entre eventos es la que se inyectó.

## D27 · El apéndice C deriva β = α/2 y llega a β = 1 − α/2 imponiendo α + 2β = 2

Status: **open** · impact: high · kind: algebraic-error

- **Lo que da la integral del propio apéndice** (App. C (C_derivations.tex) app:lindblad_beta, primer resultado encuadrado): γ(t) ∝ t^{α/2−1}  ⇒  D(t) = 1 − exp(−(t/τ)^{α/2})  ⇒  β = α/2
- **El paso «or equivalently»** (App. C app:lindblad_beta, segundo resultado encuadrado): «in the complementary normalization convention where α + 2β = 2»  ⇒  β = 1 − α/2
- **Lo que da el mismo baño en el cuerpo del documento** (§13 (13_nogo_theorem.tex) thm:nogo): Γ(t) = A·I_α[g]·t^{1+α} para TODA función filtro g

**Análisis.** Contradicción interna del documento consolidado, añadida al registro tras una pasada adversarial sobre la propia auditoría (junto con la reapertura de SDF-D6).

EL PASO NO ES UNA EQUIVALENCIA. β = α/2 y β = 1 − α/2 coinciden sólo en α = 1:
  α = 0.5 → 0.25 frente a 0.75
  α = 1.0 → 0.50 frente a 0.50
  α = 1.5 → 0.75 frente a 0.25
Pasar de una a otra exige α + 2β = 2, que es exactamente la relación que el paso invoca para justificarse. Es circular, y es el origen de la colisión de símbolos registrada como SDF-D6.

NINGUNO DE LOS DOS EXPONENTES ES EL QUE PRODUCE LA INTEGRAL. thm:nogo evalúa el mismo baño S(ω) = Aω^{−α} por el funcional estándar de defasaje y obtiene t^{1+α} para cualquier secuencia de pulsos (ver SDF-D9). El documento carga así tres exponentes temporales mutuamente incompatibles para un solo baño: t^{α/2} en el apéndice C, t^{1+α} en §13 y el t^{2−α} de Paper 2, corregido en la errata (sec:errata).

Es un apéndice heredado de Paper 1 cuya derivación refuta un teorema del mismo documento, y pasó inadvertido durante toda la consolidación.

**Resolución.** El pasaje se conserva tal cual en C_derivations.tex bajo un recuadro ERRATUM «SUPERSEDED — this derivation is refuted by Theorem thm:nogo»: se mantiene porque la cadena corregida sólo es legible frente a lo que corrige. La conclusión β = 1 − α/2 no se retira: se reetiqueta como AXIOM (Axioma 3), postulado empírico con buen ajuste y sin derivación, como concluye §13. Abierta en el apéndice A de v2.2.0 (tab:register, D27 · O · high): el axioma sigue sin derivación. Incorporada al núcleo el 2026-09-29; faltaba desde la edición consolidada.

## D28 · T4 se presenta como puerta y solo es diagnostico: beta_loc <= 1 no basta

Status: **resolved** · impact: medium · kind: convention

- **Lo publicado** (T4, noise-filter.ts): beta_loc(gamma) como criterio local de estructura
- **La puerta** (thm:gate, T1): beta <= 1 <=> existe densidad de tasas positiva

**Análisis.** La edicion consolidada registra T1 (puerta de mezcla) y T4 (exponente local) como dos transferencias, sin advertir que la primera NO se aplica puntualmente a la segunda.

C = exp(-f) es completamente monotona <=> f es funcion de Bernstein. Toda Bernstein es CONCAVA y cumple que f(g)/g no crece, lo que implica beta_loc <= 1. La implicacion NO se invierte.

CONTRAEJEMPLO EXPLICITO (boundary.ts::BERNSTEIN_COUNTEREXAMPLE):
  f(x) = sqrt(x) * (1 + 0.16*sin(3*ln x))
  beta_loc en [0.013737, 0.986263]   <- todos <= 1
  puntos con f" > 0 ..............  180   <- NO es concava

Luego f no es Bernstein, exp(-f) no es completamente monotona, y NO existe densidad de tasas positiva, pese a que el exponente local esta por debajo de 1 en todo el dominio.

CONSECUENCIA: aplicar la puerta a un exponente ajustado localmente es un error. La puerta es un enunciado sobre la funcion GLOBAL. T4 queda reetiquetada como diagnostico de estructura, no como criterio de licencia.

ALCANCE EXACTO, verificado contra la fuente: el paper NO comete el error. La tabla de transferencias etiqueta T4 como *methodological* y no afirma en ningun punto que beta_loc sea criterio de licencia; grep de local exponent / beta_loc sobre las 26 secciones no devuelve ninguna ocurrencia. El error estaba SOLO en el modulo ejecutable (applications.ts y noise-filter.ts), que es lo que el paper cita como registro completo de las transferencias. Lo que si falta en el paper es la ADVERTENCIA: una frase que impida al lector transferir la puerta al exponente local. Va a la version siguiente si la hay; el deposito v2.0.0 no se reescribe.

**Resolución.** applications.ts::TRANSFERS[T4] lleva la advertencia; boundary.ts::auditLocalExponentGate reproduce el contraejemplo y tests/boundary.test.ts lo fija con control (una KWW pura da NO-SEPARATION).

## D29 · El paper afirma que TODA plataforma da beta<1, y su propia tabla del §8 dice 1.1

Status: **resolved** · impact: high · kind: data-mismatch

- **Afirmacion universal** (§1 (intro), §21, §26 (conclusion)): Every platform in this corpus reports beta < 1
- **Tabla del propio paper** (§8, tab:three_regimes): Exponential | beta ~ 1.1 | Cluster, Product
- **Datos subyacentes** (MULTISTATE_FITS.csv, job d5n3jdk8d8hc73ch98i0): beta hasta 1.165 +/- 0.019 con R2 = 0.9999

**Análisis.** La afirmacion universal aparece tres veces en la edicion publicada y es FALSA contra los datos del propio corpus.

SIETE curvas dan beta > 1 a mas de 3 sigma, todas con R2 >= 0.9991:
  Product n=6   1.153 +/- 0.014   R2 0.9999   +11.26 sigma
  Cluster n=8   1.165 +/- 0.019   R2 0.9999    +8.64 sigma
  Cluster n=7   1.114 +/- 0.018   R2 0.9999    +6.23 sigma
  Cluster n=5   1.096 +/- 0.019   R2 0.9999    +5.11 sigma
  Product n=5   1.136 +/- 0.028   R2 0.9997    +4.88 sigma
  Product n=7   1.117 +/- 0.027   R2 0.9997    +4.40 sigma
  Product n=8   1.130 +/- 0.032   R2 0.9996    +4.11 sigma

No hace falta ir a los datos para verlo: la tabla del §8 del mismo paper reporta beta ~ 1.1 para Cluster y Product, sobre los mismos 175 circuitos. El paper se contradice consigo mismo.

QUE NO SE CAE: thm:gate es un teorema y no lo toca esto.

QUE SI SE CAE: que el corpus entero este en el dominio de la puerta. El corpus SE PARTE. Donde beta < 1 la puerta certifica representabilidad por mezcla clasica; donde beta > 1 la puerta PROHIBE esa representacion, como el propio §21 enuncia (alpha_diff > 1 => beta > 1 => mixture forbidden). El enunciado correcto es MAS fuerte que el universal, no mas debil: hay curvas en el corpus para las que la propia maquinaria del paper prohibe la lectura clasica.

Detectado al ejecutar PREREG-FITFREE-GATE-001, no por auditoria del paper. El protocolo sellado dio resultado nulo; esto salio de mirar la columna beta al lado.

**Resolución.** Fuente del paper corregida en §1, §21 y §26 para la version siguiente. El deposito v2.0.0 (10.5281/zenodo.22068343) esta congelado: corregir lo publicado exige una v2.0.1 con errata, que es decision del autor. CLAUDE.md tambien repetia la afirmacion y queda corregido. Evidencia completa en probes/fitfree_gate_results.json.

[2026-09-29] Estado abierta → resuelta, alineado con el apéndice A de v2.2.0 (tab:register2, D29 · R · high, «withdrawn in this edition, §1 and §26»): la afirmación universal está retirada en la fuente — 01_introduction.tex («It splits»: Dicke/GHZ con β<1 dentro de la puerta, los localmente entrelazados con β≈1.1 fuera) y 26_conclusion.tex («is withdrawn»). La retirada consta ya en RELEASE_NOTES_v2.1.0.md («Now withdrawn in both places»).

## D30 · El rango [0.5,1] del §21 es falso por los dos extremos, y los ajustes Dicke dan L>1

Status: **open** · impact: medium · kind: data-mismatch

- **Afirmacion** (§21, tras eq:beta_floor): beta in [0.5,1] is also the range reported across every platform
- **Observado arriba** (MULTISTATE_FITS.csv): beta = 1.165 +/- 0.019
- **Observado abajo** (MULTISTATE_FITS.csv): beta = 0.223 +/- 0.070 (Dicke n=4, R2 0.979)

**Análisis.** El rango se ofrecia como evidencia de consistencia con el suelo T3 (beta >= 1/2 para todo bano tipo Langevin generalizada). Es falso por arriba y por abajo.

POR DEBAJO DE 1/2, con ajuste utilizable:
  Dicke n=4   0.223 +/- 0.070   R2 0.979   3.94 sigma por debajo
  Dicke n=5   0.177 +/- 0.126   R2 0.951   2.57 sigma por debajo
  Dicke n=8   0.407 +/- 0.037   R2 0.992   2.50 sigma por debajo

ESTO NO REFUTA T3. T3 dice que ningun bano GLE produce beta < 1/2; observar beta < 1/2 implica por contrarreciproco que ESE bano no es GLE-describible. Lo que queda refutada es la frase de consistencia del §21, que presentaba el rango del corpus como apoyo a T3 y no lo es.

PROBLEMA DE CALIDAD ADICIONAL: cuatro de las cinco curvas Dicke tienen L ajustada por encima de 1 (1.329, 1.410, 1.558, 1.831). L es el valor de saturacion de una medida de decoherencia normalizada y no puede exceder 1. Esos ajustes son fisicamente inadmisibles con independencia de su R2, lo que debilita tambien el punto anterior: el beta < 1/2 sale de ajustes que ya fallan en otro parametro.

**Resolución.** La frase de consistencia se elimina de §21 en la fuente. El suelo T3 sigue en pie como prediccion, pero SIN el apoyo empirico que se le atribuia. Los ajustes Dicke con L>1 quedan marcados como inadmisibles.

## D31 · El paper afirma Y NIEGA que D + C = 1 sea una ley de conservacion

Status: **open** · impact: high · kind: convention

- **Nivel 1 del texto** (seccion 12, sec:info_level1): D + C = 1 carries no dynamical content and should NOT be regarded as a conservation law
- **Apendice H** (H_information_formal, app:conservation_proof): THM Information Conservation: I_total = D + C = 1, exact not approximate
- **Apendice H, corolario** (app:von_neumann): Conservation is guaranteed by the algebraic identity D + C = 1

**Análisis.** La misma identidad recibe dos tratamientos incompatibles dentro del documento publicado.

La seccion 12 hace la distincion CORRECTA y la hace explicita: separa tres niveles y dice que solo el Nivel 2 es un teorema fisico. Del Nivel 1 escribe literalmente que "carries no dynamical content and should not be regarded as a conservation law. It merely states that we have partitioned unity into two complementary fractions."

El Apendice H arrastra la promocion antigua sin corregir: presenta D + C = 1 bajo la macro THM, con demostracion formal y el remate "This result is exact, not approximate", y llega a escribir "Conservation is guaranteed by the algebraic identity D + C = 1".

QUIEN TIENE RAZON: la seccion 12. C se DEFINE como 1 - D (def:coherence), luego D + C = 1 es la definicion despejada. Es tautologia DE RUTA respecto de esa definicion, y en este caso no hay ninguna ruta alternativa: no existe otro camino que produzca D + C = 1 sin pasar por la definicion de C. Por eso aqui la palabra si aplica.

LO QUE SI ES LEY: el Nivel 2, von Neumann desde unitariedad (thm:27.1), que usa descomposicion de Schmidt y Araki-Lieb y NO es tautologico.

IMPACTO: el Apendice H apoya sobre la identidad vacia la conjetura de la paradoja de la informacion en agujeros negros ("No firewall is required, since D + C = 1 holds at all times"). Ese argumento no se sostiene sobre el Nivel 1 y hay que rehacerlo sobre el 2.

**Resolución.** Reescribir el Apendice H en v2.1.0: eliminar la promocion de D + C = 1 a teorema, dejar solo el Nivel 2 como ley fisica, y rehacer sobre el la conjetura de la paradoja de la informacion. Ver docs/CHECKLIST_2026-08-25_V2.1.0_CONSERVACION.md seccion 1.

## D32 · La derivacion de M_min dice "S = 1 bit" y calcula 1 nat, y nada arbitra entre ambos

Status: **open** · impact: high · kind: convention

- **Etiqueta del codigo** (scripts/phase20e_information_paradox (bytecode)): Verifies M_min from S = 1 bit derivation
- **Numero usado** (mismo fichero, literal 0.2821): M/m_P = 1/(2 sqrt pi) = 0.282094792, que corresponde a S = 1 NAT
- **Si fuera 1 bit** (calculo directo): M/m_P = sqrt(ln2/(4 pi)) = 0.234859320, es decir 5.1116 ug (17.2% menos)

**Análisis.** PROCEDENCIA, rastreada: M_min se DEFINIO imponiendo una condicion de entropia. El bytecode lo dice literalmente, "Calibrated tau to match entropy derivation" y "Normalized to match entropy derivation at beta = 0.931". Esa condicion se etiqueta "S = 1 bit" y el numero que usa es el de S = 1 NAT.

RETRACTACION 2026-08-25. La primera resolucion de esta entrada afirmaba que la cuestion quedaba decidida a favor del nat por una segunda ruta independiente: la cinematica, lambda_C_reducida = 2 pi r_s, cuyo 4pi parecia tener origen combinatorio distinto (circunferencia por el factor 2 de Schwarzschild, en vez de angulo solido). ES FALSO. Las dos expresiones son LA MISMA FUNCION:
    S_BH = 2 pi r_s / lambda_C_red = 4 pi G M^2/(hbar c) = 4 pi (M/m_P)^2
identicamente, con residuo <= 2.2e-16 sobre 60 decadas de masa. Luego
    lambda_C/(2 pi r_s) = 1/S_BH   EXACTAMENTE
y el supuesto discriminador (1 para nat, 1/ln2 = 1.4427 para bit) no era mas que 1/S reescrito. Era CIRCULAR.

LECCION METODOLOGICA, que es lo que hay que conservar: comprobar que dos rutas despliegan sus constantes de forma distinta NO BASTA. La prueba es si las dos expresiones son la misma funcion del parametro libre. Aqui lo son. Las cuatro caras -S_BH = 1, lambda_C = 2 pi r_s, A = 4 lP^2, y saturacion de la cota de Bekenstein- son UNA SOLA ecuacion, 4 pi mu^2 = 1.

ESTADO: la eleccion nat/bit sigue ABIERTA y fija el 20% de la masa. Nada en la geometria arbitra. El marco SDF cuenta en BITS en todo lo demas (escalera x = 1-2^-n, thm:bit con I_Q = ln2 en D/L = 1/2). Mover el marco a nats tampoco cuadra: I_Q = 1 nat cae en D/L = 1 - 1/e = 0.632, donde el corpus no tiene ninguna identidad exacta.

AGRAVANTE: bajo cualquier conteo publicado de microestados, el termino logaritmico en A = 4 lP^2 vale entre el 69% y el 208% del termino principal (a = -1/2 da 0.693, a = +0.856 da 1.186, a = -3/2 da 2.079 y con el S(M_min) = -1.079 nats, entropia negativa). "S = 1 exacto" no es un enunciado controlado en la unica area donde se usa.

**Resolución.** Seccion 22 reescrita con la retractacion explicita, la identidad eq:one_equation, la unidad declarada ABIERTA, el rango de la correccion logaritmica, y la comprobacion de que backreaction y adiabaticidad NO fallan en M_min (fallan 30-44x por debajo). Atribucion a Pankovic et al. arXiv:0709.1812 anadida. La entrada queda ABIERTA porque la unidad no esta resuelta.

## D33 · M_min = f(beta) se publico como prediccion y esta normalizada por construccion

Status: **open** · impact: medium · kind: data-mismatch

- **Lo publicado** (v1.0.0 seccion 13 discussion; figura que la titulaba como «unique prediction» (titulo abreviado: el original nombra otro producto)): M_min = f(beta) donde beta = 0.931 +/- 0.003 de LIGO GWTC
- **El codigo** (phase20e (bytecode)): M_min = (m_P/2 sqrt pi) x (h(beta)/h(0.931)), Normalized to match entropy derivation at beta = 0.931

**Análisis.** La via por D(gamma) con h(beta) = (beta+1)^(1/(beta+1)) NO produce M_min de forma independiente: se calibro para reproducir el valor de entropia justo en beta = 0.931.

  h(0.931) = 1.406037923
  h(beta)/h(0.931) evaluado en beta = 0.931 = 1.0  POR CONSTRUCCION

Luego "M_min = f(beta) con el beta de LIGO" no es una prediccion que conecte ondas gravitacionales con la masa del remanente: es el valor de entropia multiplicado por un factor que vale exactamente 1 en el punto donde se evalua. La dependencia en beta existe fuera de ese punto, pero el anclaje es la respuesta que ya se tenia.

Esto NO invalida M_min, que sigue siendo m_P/(2 sqrt pi) por la via de entropia. Invalida la presentacion de f(beta) como prediccion independiente y como puente LIGO-remanente.

**Resolución.** Retirar de la v2.1.0 toda presentacion de M_min = f(beta) como prediccion. Si se conserva la funcion, va etiquetada como parametrizacion normalizada, con la normalizacion visible.

## D34 · El reloj tau no esta fijado por el marco, y de el depende que beta valga 2/3 o 1/2

Status: **open** · impact: high · kind: convention

- **Reloj congelado** (uso implicito en el corpus): tau = hbar/(M_min c^2) constante durante la evaporacion -> beta = 2/3
- **Reloj co-movil** (la propia definicion tau = hbar/E con E = M(u)c^2): tau(u) = hbar/(M(u) c^2) -> gamma/tau = 5120 pi (M/m_P)^4 -> beta = 1/2

**Análisis.** El marco define tau = hbar/E. Durante la evaporacion E = M(u)c^2 CORRE, luego tau corre con el. Congelarlo en M_min es una eleccion, y el marco no la justifica en ningun sitio.

Con reloj co-movil el exponente en u pasa de 1 a 4/3 y el mapeo pasa de beta = d/3 a beta = d/4. Resultado: beta = 2/3 con reloj congelado, beta = 1/2 con reloj co-movil. El exponente "exacto" depende de que reloj se elija y EL MARCO NO FIJA CUAL.

Es un defecto estructural del formalismo propio, no de su aplicacion. Mientras no se derive el reloj, cualquier prediccion de beta en el sector gravitatorio no predice nada: tiene dos valores igual de defendibles separados por un 33%.

AGRAVANTE INDEPENDIENTE: en ese sector gamma se identifica con "tiempo restante hasta el final", magnitud que NO EXISTE si la evaporacion se detiene en un remanente. La definicion de gamma y la hipotesis del remanente son incompatibles tal como estan escritas.

**Resolución.** Sin resolver. Cerrarlo exige (i) demostrar dentro del marco si tau es co-movil o congelado, (ii) reconciliar tau_marco = 2 sqrt(pi) t_P con t_evap(M_min) = 640/sqrt(pi) t_P o abandonar la identificacion literal I_Q = S_BH, y (iii) redefinir gamma de forma construible con remanente.

## D35 · Densidad cosmologica media usada para calcular un flujo local: factor 6.96e5

Status: **resolved** · impact: high · kind: data-mismatch

- **Lo publicado** (seccion 23, parrafo "The exposure is affordable"): n_rem = 1.67e-25 cm^-3 -> flujo 1.16e-6 m^-2 yr^-1 -> 1 transito por 0.86 km^2 yr
- **Lo correcto** (halo local, rho = 0.4 GeV/cm^3): n_rem = 1.16e-13 m^-3 -> flujo 0.81 m^-2 yr^-1 -> 1 transito por 1.2 m^2 yr

**Análisis.** El flujo a traves de un detector terrestre lo fija la densidad LOCAL del halo, no la media cosmologica. El corpus uso la media cosmologica y subestimo el flujo por un factor 6.96e5, es decir casi seis ordenes de magnitud.

  n local  = 1.161417e-13 m^-3   (separacion media 20.5 km)
  flujo    = 0.8063 m^-2 yr^-1 unidireccional, 0.2016 con el 1/4 isotropo
  exposicion para un transito = 1.24 m^2 yr, o 4.96 m^2 yr con el 1/4

El veredicto cualitativo NO cambia -el candidato sigue siendo limitado por seccion eficaz y no por exposicion- pero se REFUERZA: no hace falta un cuadrado de 930 m vigilado un ano, basta un metro cuadrado. "La rareza no es el obstaculo" pasa de ser un argumento a ser una obviedad.

DEFECTO ASOCIADO: en la cadena de densidad numerica se usa Omega_DM h^2 = 0.1200 donde corresponde Omega_DM = 0.264157 (h = 0.674), un factor 2.201.

LO QUE ABRE: un objeto de 6.1396 ug a 220 km/s lleva 148.5785 J, energia macroscopica, y atraviesa un metro cuadrado cada ano. La seccion relevante no es la geometrica de 2.61e-66 cm^2 sino la de interaccion de marea a lo largo de una trayectoria rectilinea. Firmas candidatas: sismicas, acusticas, dano en linea recta en detectores de gran volumen.

**Resolución.** Seccion 23 corregida con el flujo local y la exposicion real. La linea de deteccion por marea queda abierta como la de mas recorrido del sector.

ADDENDUM 2026-12-21: el DEFECTO ASOCIADO no se habia aplicado. Seccion 23 seguia tomando Omega_DM = 0.12 como Omega. Corregido en la fuente sin depositar: erratum err:nrem, tabla tab:dm_candidate (n media 3.67e-25 cm^-3, separacion 1.40e3 km, flujo 2.55e-6 m^-2 yr^-1), seccion 22, conclusion y resumen. El 6.96e5 publicado se descompone en 3.16e5 (media cosmologica frente a halo local) por 2.20 (Omega_DM h^2 leido como Omega_DM). Las filas de halo local y el veredicto no cambian. dark-matter.ts lo reproduce (omegaDMFromPlanck, localHaloNumberDensity). La linea de deteccion por marea ya no esta abierta: es la propuesta de Carney et al. 2020 y el sector esta detenido.

## D36 · Atribucion faltante (Pankovic 2007) y falsador publicado no registrado (Trivedi-Loeb 2025)

Status: **resolved** · impact: medium · kind: data-mismatch

- **Lo presentado** (seccion 22, eq:Mmin): M_min = m_P/(2 sqrt pi) sin referencia externa
- **Publicado antes** (Pankovic, Predojevic y Grujic, arXiv:0709.1812 (2007); Serb. Astron. J. (2008) 15-22): la familia 4 pi mu^2 = n; M_min es el caso n = 1 autoconsistente
- **Falsador activo** (Trivedi y Loeb, arXiv:2509.20533 (2025)): el fondo estocastico de LIGO excluye la via de formacion gaussiana de reliquias de masa de Planck

**Análisis.** Dos deudas de literatura, en direcciones opuestas.

ATRIBUCION: el contenido esencial de la ecuacion 4 pi mu^2 = 1 y sus cuatro caras esta publicado desde 2007. No se reclama prioridad y hay que citarlo.

FALSADOR: existe una cota publicada en 2025 que dispara parcialmente contra la hipotesis. Excluye la via de formacion gaussiana; sobrevive la no gaussiana. Una hipotesis cuyo falsador ya se ha activado a medias esta en produccion, no en el aire, y el registro no lo recogia.

NOTA POSITIVA de la misma revision: la cota sobre reliquias derivada del corpus, beta_max = 9.76e-21 en M_i = 1e-3 kg a partir de Omega_DM h^2 = 0.1200 +/- 0.0012, reproduce la de Carr-Kohri-Sendouda-Yokoyama dentro de un factor 2.9. Eso es reproduccion independiente, no ajuste, y es lo unico del sector que toco un limite publicado y lo acerto.

**Resolución.** Ambas referencias anadidas a references.bib y citadas en seccion 22 y seccion 23.

ADDENDUM 2026-12-21: las dos fichas estaban mal. La de Pankovic llevaba un titulo y un tercer autor (Krmar) que no son los de arXiv:0709.1812; la de Trivedi-Loeb, un titulo que no es el del articulo (Phys. Dark Universe 50, 102174). Y Trivedi-Loeb no estaba citado en ninguna seccion. Fichas corregidas contra Crossref y cita anadida en DM-F1. En la misma pasada se citan los antecedentes que faltaban: MacGibbon 1987, Barrow-Copeland-Liddle 1992, Chen-Adler 2003, Lehmann et al. 2019, Carney et al. 2020, Carr et al. 2010 y 2021.

## D37 · El remanente NO puede resolver la paradoja de la informacion, y el apendice H lo insinuaba

Status: **resolved** · impact: high · kind: algebraic-error

- **Lo insinuado** (apendice H, conjetura de la paradoja): No firewall or violation of unitarity is required, since D + C = 1 holds at all times
- **La cota** (capacidad de un objeto con S = 1 nat): e = 2.718 estados, 1/ln2 = 1.4427 bits
- **Lo exigido** (unitariedad sobre el progenitor): S_i = 1.049e77 nats para masa solar

**Análisis.** Un relicto con S = 1 nat almacena 1.4427 bits. La unitariedad exigiria retener la entropia del agujero que lo produjo:
  masa solar        S_i = 1.049430e77 nats   fraccion almacenable 9.53e-78
  PBH de 1e12 kg    S_i = 2.652887e40        3.77e-41
  Sgr A*            S_i = 1.940396e90        5.15e-91

NO es artefacto de usar la ley de area en M_min, donde ya sabemos que no es fiable (ver SDF-D32). Tomando SOLO E = M_min c^2 y dejando el radio LIBRE, la cota de Bekenstein exige R >= S_i hbar/(2 pi M_min c) = 9.5695e41 m para la entropia solar, que son 1.087e15 radios del universo observable. Ningun convenio de orden 1 mueve 77 ordenes de magnitud.

CONCLUSION: "existe un remanente en M_min" y "el remanente resuelve la paradoja de la informacion" son MUTUAMENTE EXCLUYENTES, salvo bajo geometrias bag-of-gold, que hoy no tienen construccion estable, ni tasa de produccion, ni definicion del estado. El relicto puede ser reliquia inerte y candidato de materia oscura; NO puede ser almacen de informacion. Si la informacion se conserva, sale en la radiacion.

CONSECUENCIA SOBRE HAWKING: Hawking 1976 NO queda deprecado por el remanente. Se sustituye una premisa (evaporacion completa) por otra (relicto) sin resolver la paradoja: la perdida de informacion no se elimina, se reubica.

TAMPOCO ESTA PROTEGIDO TERMODINAMICAMENTE: para emision de cuerpo negro sin masa el cociente de Zurek es Delta_S_rad/|Delta_S_BH| = 4/3 exacto, luego la segunda ley generalizada PERMITE que la reliquia siga decayendo. La barrera es un postulado desnudo.

Y el coste entropico de un cuanto de energia a k_B T_H es Delta_S = 1 - a^2/(4S), que en M_min vale exactamente 3/4 y no 1: el argumento de "un nat por cuanto" falla un 25% justo donde se necesita.

**Resolución.** Seccion 23 lleva ahora la subseccion "What the remnant cannot do", con la cota de radio libre y las referencias a Preskill 1992, Giddings 1994, Susskind 1995 y Bekenstein 1994. El apendice H ya no apoya el argumento de ausencia de firewall en D + C = 1 (ver SDF-D31).

## D38 · DOS observables distintos bajo la columna D_emergence, y la particion coincide con la de beta

Status: **open** · impact: high · kind: data-mismatch

- **Cluster y Product** (MULTISTATE_RESULTS.csv): D = 1 - H(p)/n, entropia de Shannon normalizada de la distribucion medida
- **W, Dicke y BellChain** (mismo fichero, misma columna): D = 1 - p_ideal, fraccion de tiros fuera del soporte ideal
- **Lo que el paper concluye** (seccion 8, tab:three_regimes): la topologia del entrelazamiento determina el regimen de emergencia

**Análisis.** TEST DE INTEGRALIDAD, binario y no ajustable: si D = 1 - p_ideal con 4096 tiros, entonces D*4096 tiene que ser un entero exacto. Si D = 1 - H(p)/n, no tiene por que.

  W          35 valores enteros exactos    0 no enteros
  Dicke      35                            0
  BellChain  35                            0
  Cluster     0                           35
  Product     0                           35
  TOTAL     105                           70

Bajo UNA sola definicion esto es imposible: o todos son enteros o ninguno. Ejemplos crudos: Dicke D*4096 = 2315.000000 exacto; Product D*4096 = 59.194796.

Y LA PARTICION ES IDENTICA A LA DE BETA. Cluster y Product, con la definicion entropica, dan beta ~ 1.11 con R2 = 0.9999. W, Dicke y BellChain, con la definicion de soporte, dan beta < 1 o no convergen. Comparar sus beta es un ERROR DE CATEGORIA: no son el mismo observable.

YA ESTABA REGISTRADO. La auditoria interna del 19-Ene-2026 lo anoto como FATAL-1 en docs/CHECKLIST_2026-01-19_P26E_NOISE_SPECTROSCOPY.md linea 444, con la correccion marcada ALTA y estado NOTA, es decir NO APLICADA. Siete meses despues el paper se publico con los tres regimenes del seccion 8 construidos sobre ese defecto.

CONSECUENCIA: toda conclusion del corpus que compare regimenes ENTRE familias queda en suspenso. Incluye SDF-D29 y SDF-D30, que se apoyaban en esos beta, y la reinterpretacion de la banda 1<beta<=2 que se hizo hoy sobre Cluster y Product.

**Resolución.** Sin resolver, y no se puede resolver con los ficheros en disco: las distribuciones de cadenas NO se guardaron. Exige recuperar los counts crudos del job d5n3jdk8d8hc73ch98i0 en IBM Quantum, o repetir el experimento. Plan en docs/CHECKLIST_2026-08-25_V2.1.0_CONSERVACION.md seccion 10.

## D39 · El observable es CIEGO al entrelazamiento por construccion: unificar la definicion no lo rescata

Status: **open** · impact: high · kind: algebraic-error

- **Lo que el corpus concluye** (seccion 8): la topologia del entrelazamiento determina el regimen
- **Lo que el observable puede ver** (ambas definiciones de D): un funcional de la distribucion medida en la base Z
- **Lo que distingue a un estado grafo** (Hein, Eisert y Briegel, PRA 69 062311 (2004)): las FASES; la diagonal es uniforme, identica a la del estado producto

**Análisis.** TEOREMA. Bajo cualquier canal local cuyas poblaciones de salida en Z dependan solo de las de entrada -todo canal de Pauli, amortiguamiento de amplitud, relajacion termica, que son exactamente los canales de un retardo ocioso-, la distribucion medida en Z de N(rho) depende UNICAMENTE de diag(rho).

Y |G> = (prod CZ)|+>^n con CZ DIAGONAL, luego solo cambia fases:
  diag(|G><G|) = diag(|+>^n) = uniforme 1/2^n, PARA TODO GRAFO
Verificado directamente para n = 3,4,5 en cadena, anillo y estrella: delta maxima frente a 1/2^n de 2.78e-17.

Ambas definiciones de D del corpus (SDF-D38) son funcionales de la distribucion medida en Z. Por tanto D[|G>](t) = D[|+>^n](t) EXACTAMENTE, para todo t y todo grafo.

CONFIRMACION EMPIRICA INDEPENDIENTE: Product (separable, cero entrelazamiento) y Cluster (grafo 1D) dan curvas indistinguibles a 2-3 sigma de ruido de disparo en los cinco valores de n. Diferencia maxima 0.0087 a 0.0181 frente a sigma = 0.0076. No es coincidencia: es el teorema.

CONSECUENCIA, y es mas fuerte que SDF-D38: unificar la definicion de D hace comparables los beta, pero NO rescata la afirmacion sobre topologia del entrelazamiento. Ningun observable diagonal en la base puntero puede detectarla en este diseno. Hace falta OTRO OBSERVABLE, no otro ajuste: testigo de coherencia multicubit, oscilacion de paridad, o tomografia de las off-diagonales.

Los ingredientes son estandar y no se reclaman: diagonal uniforme de los estados grafo (Hein-Eisert-Briegel 2004), einseleccion y base puntero (Zurek 1981, 1982), canal de amortiguamiento como cadena de Markov clasica sobre poblaciones (Nielsen-Chuang cap 8). Lo que se aporta es el enunciado combinado como CRITERIO DE VALIDEZ de un observable de decoherencia, aplicado a este corpus.

**Resolución.** Sin resolver. Exige rediseno experimental con un observable NO diagonal en la base puntero. Hasta entonces, toda lectura de estos datos en clave de entrelazamiento queda retirada, incluida la del propio seccion 8.

## D40 · CAUSA RAIZ: el experimento mide T1, no defasaje, y da lo mismo en las cinco familias

Status: **resolved** · impact: high · kind: data-mismatch

- **Lo que el corpus concluye** (seccion 8, tab:three_regimes): tres regimenes de emergencia determinados por la topologia del entrelazamiento
- **Lo que reproduce los datos** (p_max de MULTISTATE_RESULTS.json, 25 curvas): relajacion T1 hacia |0...0> mas fidelidad de lectura. DOS parametros de hardware.

**Análisis.** ARGUMENTO DECISIVO, y es de una linea. El estado inicial es |+>^n. Medido en Z da distribucion UNIFORME, entropia maxima. El DEFASAJE PURO no cambia poblaciones, luego la distribucion en Z se queda uniforme a todo t y D = 1 - H/n seria IDENTICAMENTE 0.

Observado: D sube de 0.014 a 0.88, y p_max sube de 0.009 a 0.864. La distribucion SE CONCENTRA. Eso no lo hace el defasaje: lo hace la RELAJACION T1 hacia |0...0>.

AJUSTE. Modelo de dos parametros, ambos propiedades del HARDWARE y ninguno del estado:
  p0(t) = 1 - 0.5 exp(-t/T1);  lectura con fidelidad f;  p_max = (f p0 + (1-f)(1-p0))^n
Resultado sobre las 25 curvas:
  Product   R2 0.988 - 0.996      T1 8.48 - 9.40 us
  Cluster   R2 0.990 - 0.997      T1 8.77 - 9.47
  Dicke     R2 0.818 - 0.997      T1 7.27 - 9.92
  W         R2 0.957 - 0.986      T1 8.74 - 10.44
  BellChain R2 0.600 - 0.963      T1 5.51 - 8.49
  GLOBAL: T1 = 8.894 +/- 1.144 us, CV 12.9 %

LA MISMA T1 EN LAS CINCO FAMILIAS. Los tres regimenes, la particion de beta y toda lectura en clave de topologia son UN SOLO TIEMPO DE RELAJACION medido de cinco maneras con dos observables distintos (ver SDF-D38).

CONSECUENCIA SOBRE EL CANAL: la relajacion T1 CEDE ENERGIA al entorno, luego dQ != 0 en este experimento. Corrige la afirmacion previa de esta sesion de que el canal tenia dQ = 0, que suponia defasaje. Es amortiguamiento de amplitud, no defasaje puro.

CONSECUENCIA SOBRE EL MARCO: un ajuste KWW de tres parametros (L, tau, beta) sobre una curva generada por dos parametros de hardware esta SOBREPARAMETRIZADO. El beta resultante no mide dispersion de tasas: absorbe la forma de (1 - 0.5 e^{-t/T1})^n, que no es una KWW.

BellChain n=4,5 dan los peores R2 (0.60, 0.795) y son precisamente las curvas no monotonas y las saturadas en D=1. El modelo T1 no las explica, y tampoco pretende: son estados mal preparados o mal medidos.

**Resolución.** Condicion de cierre (registrada antes de la medida): NO se arreglaba recalculando D. Exigia un experimento distinto: medir en una base sensible a FASE (oscilacion de paridad, tomografia de off-diagonales) y separar T1 de T2 con secuencia de eco. Diseno en docs/CHECKLIST_2026-08-25_V2.1.0_CONSERVACION.md seccion 10. Los datos de p_max que permiten este diagnostico estaban en output/phase_26E_multistate/MULTISTATE_RESULTS.json, fuera del arbol del repo del paper.

[2026-09-29] Estado abierta → resuelta, alineado con el apéndice A de v2.2.0 (tab:register2, D40 · R · high, «closed by Sec. sec:gate_hardware»): su condición de cierre era un diseño que separase relajación y defasaje bajo una sola definición, y es lo que hace §7b (07b_gate_on_hardware.tex, P31: brazo T₁ frente a eco de Hahn, observable ⟨Z⟩ por qubit). Se cierra sobre esa base y ninguna otra: NO cierra SDF-D38 ni SDF-D39, cuyas condiciones de cierre nombran el experimento multiestado y exigen un observable que vea el entrelazamiento.

## D41 · El lado de Fourier del polo no es empiricamente accesible: dos criterios independientes aceptan beta=4

Status: **open** · impact: medium · kind: domain-mismatch

- **Lo que se pretendia medir** (diseno P31, primera version): clasificacion de tres: Laplace (b<=1) / intermedia (1<b<=2) / prohibido (b>2)
- **Lo que se mide de verdad** (simulacion, 120 realizaciones por punto, configuracion desplegada): NNLS con nucleo coseno y Toeplitz de Caratheodory aceptan b=2.4, 3.0 y 4.0 el 100 % de las veces

**Análisis.** La estructura del polo es DUAL y esta verificada. Sea rho(beta) el orden maximo de momento finito de la medida asociada. Vale beta en TODO el interior y salta a INFINITO en exactamente dos puntos: beta=1, donde la misma curva exp(-x) es una delta leida como transformada de Laplace y una Cauchy leida como transformada de Fourier; y beta=2, techo de Bochner, donde la estable simetrica degenera en gaussiana. Medido por indice de Hill sobre 4e5 muestras: 0.303 / 0.507 / 0.721 / 0.951 frente a beta = 0.3 / 0.5 / 0.7 / 0.9.

PERO el borde SUPERIOR no es medible con datos de este tipo, y eso no es una tolerancia mal puesta: para beta>2 la parte negativa de la transformada de exp(-t^beta) es exponencialmente pequena, y 12 puntos con ruido binomial no la resuelven. Se probaron DOS criterios independientes y ambos aceptan beta=4.0 el 100 % de las veces.

DESCARTADO POR MEDICION, y se registra para que no vuelva a proponerse: un estimador de la tasa de divergencia de E[lambda] truncada -la pendiente de log E frente a log Lmax, que en teoria vale 1-beta- da dispersion de +-0.5 por realizacion y sesgo de +0.34 en beta=0.6. Cincuenta veces peor que el ajuste directo. Funcionaba en los extremos, beta=0.4 y beta=1.0, que es exactamente el patron de error del bloqueante B1: probar los casos faciles y llamar a eso verificacion.

**Resolución.** P31 localiza el polo beta=1 y NADA MAS. Cualquier lectura sobre beta=2 queda etiquetada como inferencia, no como medida. El estimando declarado pasa a ser beta CON INTERVALO, es decir la distancia con signo al polo: sesgo <=0.002, sigma ~0.016 por qubit, cobertura del IC 95 % entre 92 y 99 %, potencia del 100 % para excluir beta=1 cuando |beta-1|=0.1, y falso positivo del 4.5 % en beta=1 exacto frente a un nominal del 5 %.

## D42 · El §20 afirma que los revivals son frenadas y que ninguna operación local revierte la flecha: lo falsa la medida

Status: **resolved** · impact: high · kind: data-mismatch

- **Lo publicado** (§20 (20_anti_quantum.tex) sec:anti_quantum_emergence · interpretación física de thm:anti_process): «Revival phenomena … represent temporary slow-downs along this flow, not reversals» · «an arrow of time … that no local operation can reverse»
- **Lo medido** (§7b (07b_gate_on_hardware.tex) sec:p31_split y sec:p31_confirm · PAPER_NUMBERS (monotonia, transicion)): un solo pulso X revierte f_rev = 1 − T₂*/T₂ = 0.674 (mediana, 18 qubits) del defasaje libre; el eco SUBE en 10/220 tramos > 3σ (z máx +11.01, 7/20 qubits); control T₁: 0/220
- **Lo que los datos sí sostienen** (§3 (03_information_geometry.tex) thm:backflow_bound): el teorema ADMITE la recoherencia y la acota

**Análisis.** Con SDF-D44, primera entrada del registro retirada por medida y no por álgebra. §20 sostiene dos cosas: que los fenómenos de revival son frenadas a lo largo del flujo y no reversiones, y que la flecha de la decoherencia no la revierte ninguna operación local. Las dos caen con P31 (ibm_marrakesh, 20 qubits, job da71kqu0ukec7382mm5g):
  · un pulso X —una unitaria local— reenfoca una fracción mediana f_rev = 0.674 del defasaje de inducción libre (rango [0.142, 0.858], 18 qubits con T₂* medible);
  · la curva del eco SUBE: 10 de 220 tramos por encima de 3σ, 6 por encima de 5σ, z máx = +11.01, repartidos en 7 de 20 qubits. El brazo T₁ —mismo aparato, misma sesión, mismo layout— da 0 de 220, con 0.30 falsos positivos esperados;
  · el testigo de Breuer–Laine–Piilo coincide: N mediana 0.00827 en el eco, no nula en 12 de 20 qubits (7 significativos a 3σ), frente a 0.00000 en los veinte del control.

Una subida no es una frenada. Lo que los datos sí sostienen es thm:backflow_bound (§3), que admite la recoherencia y la acota; el teorema en sí sobrevive (RELEASE_NOTES_v2.1.0.md: «The theorem itself survives»).

Nota de contexto: esas notas de versión le atribuyen además un primer test en hardware —2 de 20 qubits superan la cota a más de 3σ, uno de ellos dentro de sus hipótesis (β < 1), sugerente tras multiplicidad, no decisivo—. Ese test no consta en el cuerpo de v2.2.0, y cae en lo que §7b retira de esta corrida: la cota (1−β)·L·e⁻¹ (eq:backflow_bound) se evalúa con β y L ajustados, y §7b retira toda cantidad que pase por el estimador de β porque disparó el falsador pre-registrado del brazo T₁ (sec:p31_falsifier). Lo que falsa §20 no pasa por ese estimador: la subida del eco (conteo de monotonía) y el testigo BLP están entre lo que §7b mantiene en pie, y f_rev es un cociente de tiempos, 1 − T₂*/T₂.

**Resolución.** Resuelta en el apéndice A de v2.2.0 (tab:register2, D42 · R · high, «falsified by measurement»), desde v2.1.0. La retirada vive en el registro y en §7b: la fuente de 20_anti_quantum.tex conserva literalmente las dos frases (interpretación física de thm:anti_process y sec:anti_quantum_emergence). Incorporada al núcleo el 2026-09-29.

## D43 · Exponentes leídos sin reportar su bondad de ajuste

Status: **open** · impact: high · kind: data-mismatch

- **Lo que hace el corpus** (Parte II (part:validation): §6 sec:hardware, §7 sec:hardware_torino): β ajustado leído como exponente sin χ²/dof; un no-rechazo a baja potencia tratado como adecuación
- **Rama hardware — abierta** (§7b (07b_gate_on_hardware.tex) sec:p31_nofit · §24 (24_open_problems.tex) sec:open_goodness): a σ/C ≈ 0.011 la KWW de dos parámetros se RECHAZA: χ²/dof mediana 11.49 (eco) y 1598 (Ramsey)
- **Rama ringdown — contestada** (§7h (07h_scales_and_ligo.tex) sec:scales_d43 · App. G tab:ligo_events · data/ligo_ringdown_38events.csv): χ²/dof por evento: mediana 1.0226 en [1.0150, 1.2246], 0 de 38 por encima de 2; R² mediana 0.994977, mínimo 0.986521

**Análisis.** Abierta en v2.1.0 por la propia medida de P31. A la precisión de ese diseño (σ/C ≈ 0.011 en el eco, 0.008 en T₁) la forma de Kohlrausch se rechaza en los dos brazos de defasaje, y el β ajustado (0.9011 en el eco) es la salida de un modelo que los datos rechazan. Las secciones de hardware anteriores ajustan la misma forma a curvas con mucha menos potencia por punto, y allí no se rechazó. Las dos cosas son compatibles con dos situaciones muy distintas —que aquellas curvas sean de verdad KWW, o que nunca se probaron con potencia suficiente para rechazar nada— y los datos presentes no las separan. Un no-rechazo con poca potencia no es evidencia de adecuación: es ausencia de evidencia en los dos sentidos.

RAMA RINGDOWN, CONTESTADA en v2.2.0 con una columna que ya estaba en el repositorio (chi2_dof del catálogo de 38 eventos): mediana 1.0226, rango [1.0150, 1.2246], 0 de 38 por encima de 2; R² mediana 0.994977, mínimo 0.986521. Los ajustes no se rechazan, y aquí el no-rechazo sí pesa, porque a ese R² la potencia para rechazar está presente.

NO CONFUNDIR con la dispersión ENTRE eventos (χ²/ν = 2.785, Birge 1.669; ver SDF-D26): eso no es bondad de ajuste sino ausencia de un β común, y concuerda con las razones de Birge de 10 a 26 entre los veinte qubits de P31 (sec:p31_birge). En dos dominios que no comparten escala hay un exponente por fuente y ninguno para la clase.

RAMA HARDWARE, ABIERTA, y condiciona la lectura de todo β ajustado de la Parte II. La cerraría recalcular la bondad de ajuste de cada curva publicada a su propia precisión y reportarla junto al exponente: no exige tiempo de hardware nuevo, sólo los counts crudos. Para parte del corpus existen; para la corrida multiestado no (SDF-D38).

**Resolución.** Parcial en el apéndice A de v2.2.0 (tab:register2, D43 · P · high): primera entrada con el código P, contestada para la rama ringdown (sec:scales_d43) y abierta para el corpus de hardware (sec:open_goodness). Se cuenta aparte de resueltas y abiertas. Cifras ringdown: columnas chi2_dof y r_squared de sdf-decoherence-paper/data/ligo_ringdown_38events.csv; cifras hardware: kww_chi2_dof_mediano por brazo en PAPER_NUMBERS. Incorporada al núcleo el 2026-09-29.

[2026-12-21] Estado parcial → abierta: la rama ringdown se contestó con 38 ajustes de ligo_ringdown_38events.csv son datos SIMULADOS (SDF-D49). Queda la rama hardware, que es la que importa.

## D44 · PRED-30.4 y la afirmación de que N se calcula desde el β ajustado: falsadas por medida

Status: **resolved** · impact: high · kind: data-mismatch

- **La predicción** (§25 (25_discussion.tex) PRED-30.4): la medida de Breuer–Laine–Piilo cumple N > 0 para sistemas con β < 0.8
- **La versión fuerte** (§12 (12_information_conservation.tex) sec:info_experiment, «Non-Markovianity quantification»): α = 2(1−β) permite calcular N desde el β ajustado sin espectroscopía de ruido independiente
- **Lo medido** (§7b sec:p31_pred304, tab:p31_pred304 · PAPER_NUMBERS (pred_30_4)): eco: β mediana 0.9011, N mediana 0.00827 · T₁: β mediana 0.9070, N = 0.00000 en 20/20 qubits — el mismo β a seis milésimas, memoria opuesta

**Análisis.** Las dos se prueban con el protocolo que ellas mismas nombraban, qubit a qubit, y fallan en las dos direcciones:
  · β < 0.8 no es suficiente: de los 6 qubits del eco con β < 0.8, 2 dan N = 0;
  · ni necesario: 8 de los 14 qubits con β ≥ 0.8 dan N > 0;
  · la correlación β–N dentro del brazo es −0.299, de signo contrario al predicho.

La comparación decisiva es entre brazos: medianas de β 0.9011 y 0.9070 (diferencia 0.0059) con N mediana 0.00827 y 0.00000. Una cantidad que toma valores opuestos al mismo β no es función de β: el β ajustado no determina N y no sustituye a la espectroscopía de ruido.

Es una predicción de este marco, refutada por un experimento que este marco diseñó. La medida BLP en sí no queda afectada: §7b la usa como criterio independiente (sec:p31_confirm).

Nota de contexto: §7b retira de esa misma corrida toda cantidad que pase por el estimador de β, porque disparó el falsador pre-registrado del brazo T₁ (sec:p31_falsifier); el apéndice A registra D44 igualmente como falsada por medida.

**Resolución.** Resuelta en el apéndice A de v2.2.0 (tab:register2, D44 · R · high, «falsified by measurement»), desde v2.1.0. PRED-30.4 lleva ERRATUM «Falsified in this edition» en §25 y el punto de §12 lleva «Tested and withdrawn». Incorporada al núcleo el 2026-09-29.

## D45 · La coordenada es intensiva: no puede representar una entropía extensiva, y el marco no tiene dónde poner un agujero negro

Status: **open** · impact: high · kind: domain-mismatch

- **Lo que admite la coordenada** (§7h (07h_scales_and_ligo.tex) sec:scales_extensive): x = D/L acotada; H₂ sobre ella llega como máximo a H₂(1/2) = ln 2 = 0.6931 nats, un bit por grado de libertad
- **Lo que exige un horizonte** (misma sección, con S_BH/k_B = 4π(M/m_P)²): S_BH(60 M☉)/k_B = 3.776×10⁸⁰: razón 5.45×10⁸⁰ frente al máximo de la coordenada
- **Alcance declarado en el sector gravitatorio** (§22 (22_gravitational.tex) sec:gravity_decoherence): lo que se define allí es una longitud de coherencia, no una teoría de la gravedad; «a black hole enters this work only as an external datum»

**Análisis.** Abierta en v2.2.0 por el propio marco contra sí mismo. La coordenada x = D/L es intensiva y acotada; la entropía de Bekenstein–Hawking es extensiva y no acotada. Para 60 M☉, S_BH/k_B = 3.776×10⁸⁰, una razón de 5.45×10⁸⁰ frente a 0.6931 nats: no un número grande, sino dos magnitudes sobre un mismo eje.

NINGÚN PUNTO SIRVE. Un horizonte es máximamente clásico en DESCRIPCIÓN (sin pelo más allá de (M, J, Q)), lo que lo manda a x → 1; y máximo en entropía TOTAL, lo que lo pondría en x = 1/2. Como H₂ → 0 en x → 1, ningún punto único cumple las dos cosas.

No se arregla eligiendo un punto mejor: hace falta una segunda magnitud, EXTENSIVA —un conteo de grados de libertad— que el marco no lleva. Es el precio de sec:scales_ceiling: lo adimensional no cuenta. Consecuencia: la entropía gravitatoria entra sólo como dato externo, y eq:rs_sqrt_s (R_s = 2ℓ_P·√(S/4πk_B)) reescribe dos relaciones estándar con S_BH como entrada externa; no deriva nada aquí.

**Resolución.** Declarada como limitación abierta en sec:scales_extensive y recordada en §22 (sec:gravity_decoherence: «That is register entry D45, and it is open»). Abierta en el apéndice A de v2.2.0 (tab:register2, D45 · O · high). La cerraría incorporar al marco una magnitud extensiva que hoy no tiene. Incorporada al núcleo el 2026-09-29.

## D46 · La escalera de ligadura omitía el helio —su techo electrónico— y no declaraba su conversión a bits

Status: **resolved** · impact: high · kind: data-mismatch

- **La escalera del corpus** (docs/CHECKLIST_2026-08-25_V2.1.0_CONSERVACION.md §5.8 · citada en §7g (07g_closed_shells.tex) sec:ladder_gap): rango electrónico hasta la ionización del hidrógeno, 758.96 bits; constante de conversión no escrita
- **La conversión, recuperada de su propio dato** (sec:ladder_gap): 13.5984 eV / 758.96 bits = 0.017917 eV/bit ≈ k_BT·ln2 a 300 K (0.017919 eV/bit), al 0.012 %
- **El escalón que faltaba** (§7g sec:he_ceiling · tab:noble_series): ionización del He, 24.5874 eV = 1372.28 bits (constante de la escalera) o 1372.12 (k_BT·ln2 a 300 K); He/H = 1.8081

**Análisis.** Encontrada y resuelta en la misma pasada (v2.2.0). La primera energía de ionización del helio, 24.5874 eV, es el máximo absoluto de la tabla periódica; el siguiente, el neón, llega a 21.5646 eV (87.71 %). El techo del rango electrónico es el helio, no el hidrógeno: 80.8 % por encima. El escalón siguiente es nuclear por nucleón, 4.74×10⁸ bits, un factor 3.45×10⁵ (5.5 órdenes de magnitud): nada electrónico cruza ese hueco.

LA CONVERSIÓN no estaba declarada, pero se recupera del propio dato de la escalera: 13.5984/758.96 = 0.017917 eV/bit, que coincide con k_BT·ln2 a 300 K (0.017919 eV/bit) al 0.012 %. La escalera era Landauer a temperatura ambiente.

LA RESTRICCIÓN ES PARTE DE LA RESOLUCIÓN. «1372 bits» no es invariante: lo fija la referencia de 300 K, y todo valor absoluto de la escalera se mueve con esa elección. Lo que no se mueve es el cociente He/H = 1.8081. Las razones de la escalera transfieren; sus valores absolutos no.

**Resolución.** Resuelta en el apéndice A de v2.2.0 (tab:register2, D46 · R · high): §7g añade el helio como techo del rango electrónico, declara la conversión (Landauer, k_BT·ln2 a 300 K) y restringe el uso de la escalera a razones. Atribución: energías tabuladas, estructura de capas estándar y k_BT·ln2 de Landauer; que las razones adimensionales transfieran y los valores absolutos no es el teorema de Buckingham, «nobody's here» (07h, sec:scales). El marco aporta sólo la coordenada en que se comparan (07g: «What is new is the coordinate in which they are compared»). Incorporada al núcleo el 2026-09-29.

## D47 · §7f hacía de la casilla vacía la prueba de si δQ es todo el criterio; el contraejemplo de §7d ya respondía que no

Status: **resolved** · impact: high · kind: algebraic-error

- **La casilla, decisiva** (07f_channel_quadrant.tex:71-75 (sec:quadrant), texto de v2.2.0): «separated by a single bit, δQ … which is why the missing cell is decisive rather than decorative»
- **La consecuencia del falsador** (07f_channel_quadrant.tex:103-104 (sec:quadrant_empty), texto de v2.2.0): si la casilla diera el veredicto de T₁, «δQ would be the entire criterion … the quadrant would collapse to a single division»
- **El contraejemplo, en la misma edición** (07d_entropies_and_work.tex:79-82 (sub:conservation_content)): desfase markoviano de una sola tasa: δQ = 0 y densidad de tasas positiva (una delta en 1/T_φ), es decir, el veredicto de T₁
- **La memoria también separa los brazos** (07b_gate_on_hardware.tex tab:p31_pred304): 𝒩 mediana 0.00827 (eco) frente a exactamente 0.00000 en los 20 cúbits (T₁)

**Análisis.** La consecuencia que §7f atribuía a su falsador era imposible antes de medir: §7d ya exhibe un canal con δQ = 0 y el veredicto de T₁, así que ningún resultado de la casilla vacía puede hacer de δQ el criterio. El tipo es algebraic-error porque la afirmación la contradice un cálculo exacto del propio corpus, no un dato.

Además, la comparación de P31 que parecía aislar δQ no lo aísla: los brazos de eco y de T₁ difieren también en memoria (tab:p31_pred304). Sobre los canales modelo, la puerta de Gram (boundary.ts) acepta una tasa o cualquier mezcla de tasas (Bernstein) y refuta en cuanto el registro resuelve dinámica propia del entorno: el color del ruido, un compañero discreto o el arranque cuadrático de todo acoplamiento unitario. Lo hace en las dos filas del cuadrante (docs/probes/gate-forms-2026-12-21/RESULT.txt). El veredicto sigue al entorno, no a δQ ni a la reversibilidad.

Distinta de la entrada Q-6 reservada en PLAN_2026-11-09 §10.1 (el falsador de §7f): aquélla trata de CUÁNDO dispara (fuera de resonancia, en el modelo); ésta, de QUÉ significaría que disparase. Precedente parcial: la auditoría de P32 (probes/p32/design/all.json) ya la llamó non-inference para el intercambio programado, donde F7 sólo dispara si falla la implementación. Esta entrada lo extiende a cualquier resultado.

El prereg sellado prereg_cell_lit NO queda afectado: su clase COLLAPSES dice «FAIL of the 07f PRED and the reversibility bit, for this system», y no afirma que δQ sea el criterio.

**Resolución.** 2026-12-21, con OK del owner: §7f reescrita en dos pasajes. La consecuencia del falsador queda reducida a «el bit de reversibilidad no llevaría información sobre el veredicto, para ese sistema y a esa resolución», y la casilla se mantiene como la única configuración donde el segundo bit varía con δQ ≠ 0. Ninguna cifra cambia. La página /ciencia que reflejaba §7f se retiró el mismo día (archive/ciencia_frontend). Primera entrada escrita después de v2.2.0: cuenta en PENDING_REGISTER_EDITION, no en REGISTER_EDITION. Toma el número D47 por la regla C-22 (a) (números asignados al escribir); el bloque reservado de PLAN_2026-11-09 §10.1 pasa a D48–D56.

## D48 · eq:pred_photo da hbar/E_exciton, menos de un femtosegundo, y el texto cita 200-600 fs

Status: **resolved** · impact: medium · kind: algebraic-error

- **Lo publicado** (18_biological.tex:327-333 (eq:pred_photo), Paper 1 §2c): tau_photo = tau_P/(E_exciton/E_P) ~ 200-600 fs, «consistent with the observed coherence lifetimes of 300-700 fs in the FMO complex»
- **La identidad** (tau_P = sqrt(hbar G/c^5), E_P = sqrt(hbar c^5/G)): tau_P * E_P = hbar EXACTAMENTE, luego tau_photo = hbar/E_exciton
- **Lo que da la formula** (biology.ts photosyntheticCoherenceTime()): 1.2 eV -> 0.549 fs; 1.5 eV -> 0.439 fs; 1.8 eV -> 0.366 fs; 2.0 eV -> 0.329 fs

**Análisis.** La prediccion no se sigue de su formula. Como tau_P E_P = hbar, la ecuacion es hbar/E_exciton, el periodo de Bohr del exciton dividido por 2 pi, y para excitones de 1.2-2.0 eV vale 0.33-0.55 fs: unas 10^3 veces menos que los 200-600 fs del texto. Para obtener 300 fs haria falta E ~ 2.2 meV (unos 18 cm^-1), nada parecido a un exciton. El acuerdo con los 300-700 fs de FMO (Engel 2007) era con una formula mal evaluada, no con la formula.

Aparte, y sin que cambie el veredicto: las pulsaciones largas de FMO se atribuyen hoy a coherencia vibracional o vibronica, no a coherencia electronica de larga vida (Duan et al. 2017, PNAS 114, 8493). biology.ts implementaba la misma formula y devolvia valores subfemtosegundo sin que ningun test los comparase con la cifra citada.

Ninguna otra cifra del paper depende de esta: el escalon biologico de la jerarquia (11_lambda_hierarchy) usa Lambda ~ 1e-30, no E_exciton.

**Resolución.** 2026-12-21, con OK del owner: nota de errata en §18 junto a eq:pred_photo, que retira la prediccion; cita de Duan et al. 2017 en §18 y §25; test que fija hbar/E en tests/biology.test.ts. Encontrada por PRIORART_2026-12-21_BIOLOGY_AND_CHEMISTRY.md. Segunda entrada posterior a v2.2.0: cuenta en PENDING_REGISTER_EDITION. Toma el numero D48 por la regla C-22 (a); el bloque D48-D56 reservado en PLAN_2026-11-09 §10.1 quedo detenido el mismo dia (CLAUDE.md §2b).

## D49 · Los 38 «ringdowns de LIGO» son datos simulados con β ≈ 0.95 de entrada, publicados como observaciones

Status: **resolved** · impact: high · kind: data-mismatch

- **Lo publicado, v1.0.0 a v2.2.0** (22_gravitational.tex (eq:beta_ligo) · App. G (app:ligo) · data/ligo_ringdown_38events.csv · README): β_LIGO = 0.931 sobre 38 eventos de LIGO/Virgo, a 13.8σ, 20.9σ o 12.5σ de β = 1; datos «vía GWOSC»
- **Lo que generó el fichero** (scripts/run_phase15_complete.py del repositorio anterior (commit de54d89)): β_true ~ N(0.95, 0.03) recortada a [0.85, 1.05], np.random.seed(42), error con suelo 0.02; la cabecera dice «datos sintéticos»
- **La comprobación** (scripts/audit_2026-12-21/ligo_catalogue_is_simulated.py): 266 de 266 valores depositados (β, σ_β, τ, R², χ²/dof, ΔAIC, SNR) reproducidos dígito a dígito
- **Las «cinco plataformas»** (06_hardware_fez.tex (tab:cross_platform) · data/cross_platform_validation.csv): sólo IBM es hardware: LIGO es esta simulación, IonQ (0.940) y Quantinuum (0.970) son modelos de ruido, y la quinta es el límite ideal

**Análisis.** Reales son los nombres de evento y las columnas de catálogo (masas, espines, distancias). Simulado es todo lo ajustado. El checklist del 2026-01-06 lo anotaba («Datos sintéticos con β_true ~ 0.95 ± 0.03»); el 2026-01-08 se publicó como medida y la etiqueta sólo reaparece dentro de una figura de v1.0.0 (Fig. 4, «GW150914 (simulated)»), cuyo pie la presenta como análisis del evento. v1.0.0 contó además los valores de IonQ y Quantinuum, también simulados, en una significancia combinada de 15.0σ.

Cae con ello: β_LIGO en todas sus formas, α = 0.138, la comparación entre plataformas, SDF-D12 y SDF-D26 (invalidadas) y la rama ringdown de SDF-D43 (que vuelve a abierta). El χ²/dof ≈ 1 y la dispersión entre eventos describen al simulador.

Es un error de otra clase que los demás del registro: aquí ningún texto contradice a su fichero. El fichero no es lo que su descripción dice, y cotejar texto contra fichero no puede verlo. Lo ve trazar cada fichero hasta el programa que lo escribió.

**Resolución.** 2026-12-21, decisión del owner: retractado en la versión de cierre (docs/publication_closure, abstract y sección propia) y con notas de errata en la fuente congelada. El CSV no se distribuye como dato en la versión de cierre. Los módulos que lo leen (ringdown.ts, gravity.ts, hierarchy.ts, datasets.ts) lo marcan como simulado y conservan sus cifras sólo como registro de lo publicado. Informe: docs/AUDIT_2026-12-21_DATA_PROVENANCE.md.

## D50 · Apéndice E: dos tablas no coinciden con lo registrado y otros dos datos no tienen fuente

Status: **resolved** · impact: high · kind: data-mismatch

- **Fase 21, impreso** (E_raw_data.tex (tab:phase21)): C: Bell 0.943, GHZ₃ 0.871, W₃ 0.912, GHZ₄ 0.782, GHZ₅ 0.694; job IDs «cv8k…»
- **Fase 21, registrado (y en §6 y §7 del propio paper)** (resultados de la Fase 21 en ibm_torino): C: 0.982, 0.955, 0.121, 0.929, 0.881; «cv8k…» se decodifica a marzo de 2025, nueve meses antes del primer job del corpus
- **Fase 26C, impreso frente a registrado** (E_raw_data.tex (tab:phase26c)): β(n = 3…8): 1.013, 0.872, 0.761, 0.683, 0.614, 0.557 frente a 0.666, 0.519, 0.414, 0.398, 0.329, 0.276
- **Sin fuente** (E_raw_data.tex (tab:lambda_sample; app:phase29_data)): la tabla de Λ (²⁰⁸Pb, ⁵⁶Fe, He, Cs, N≡N, C–C) y β_Mercury = 0.993 ± 0.004

**Análisis.** Los valores registrados son los que usan el cuerpo del paper y la ley β(n) = 1.679/n^0.844; los impresos en el apéndice no salen de ningún fichero encontrado. La tabla de Λ atribuye a «NMR» vidas medias nucleares en fm/c, que la RMN no puede medir. El resultado guardado de Mercurio no contiene ningún β.

**Resolución.** 2026-12-21: las cuatro cosas se retiran. Nota de errata en E_raw_data.tex; en la versión de cierre, tabla de lo retirado.

## D51 · P31: la variación de la tasa de defasaje entre circuitos no está controlada, y bastaría para el resultado del eco

Status: **open** · impact: high · kind: domain-mismatch

- **Lo publicado en v2.1.0 y v2.2.0** (07b_gate_on_hardware.tex (sec:p31_split)): el brazo T₁ demuestra que las subidas del eco no son un artefacto, «because both are shared»
- **Lo que el control no comparte** (RAW_20260825T224207Z.json.gz · DRIFT_RAW_20260825T225421Z.json.gz): cada retardo es un circuito distinto, enviados en orden creciente; sólo T₁ se repitió en orden barajado; T₁ usa 24 576 disparos en todos los retardos y el eco de 1 967 a 61 404
- **Cuánta variación bastaría** (output/closure_chi2min/PAPER_NUMBERS_drift_limit.json): con circuitos markovianos: si varía toda la tasa del eco, un 5 % supera el nivel en el 85 % de las curvas y un 7 % en el 94 %; si varía sólo la parte de defasaje puro, un 10 % en el 91 %. Observado: 16 de 20. En T₁ los datos no admiten más de un 1 %

**Análisis.** La covarianza del test (y la de v2.1.0) sólo lleva ruido de disparo. Si la tasa cambia de un circuito a otro, la curva puede salir del cono aunque cada circuito sea markoviano. El control excluye esa variación en la relajación, no en el defasaje. El cálculo es posterior al resultado y no forma parte del plan sellado: muestra que la variación BASTA, no que ocurriera. El mismo límite alcanza a las subidas, a BLP y al NNLS publicados, que también comparan circuitos distintos.

**Resolución.** Sin resolver con los datos existentes. La cerraría repetir el brazo de eco en orden aleatorio con varios circuitos por retardo, de modo que la dispersión entre repeticiones entre en la covarianza; es un experimento nuevo y las reglas de cierre no lo permiten. Mientras tanto, el enunciado admisible es «no son una sola mezcla ESTACIONARIA de tasas reales a la precisión del ruido de disparo».

## D52 · P31: «17 de 20» cúbits refutados sin corrección por comparaciones múltiples; con ella son 14

Status: **resolved** · impact: medium · kind: formula-variant

- **Publicado** (07b_gate_on_hardware.tex (tab:p31_channels)): NNLS con 200 tasas, χ² con n − k grados de libertad, α = 0.01 por cúbit: 17/20 (eco), 1/20 (T₁)
- **Plan sellado** (prereg_closure_chi2min.json · PAPER_NUMBERS_20261221T202652Z.json): χ²_min con 12 grados de libertad, α = 0.01/20 y dos versiones: 14 refutados, 2 débiles, 4 aceptados (eco); 1/20 (T₁)

**Análisis.** q3 y q8 pasan a débiles y q17 a aceptado. El estadístico nuevo es conservador: sólo puede retirar refutaciones de las publicadas, no añadirlas.

**Resolución.** 2026-12-21: la versión de cierre da 14 de 20 y cita el 17 como cifra anterior. La lectura de ambas queda sujeta a SDF-D51.

