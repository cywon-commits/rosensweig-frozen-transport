# 굳힌 Rosensweig 격자 위의 위상적 콜로이드 수송 — 단위포 1차 계산

(2026-12-13, 첫 고조파 모형, 이론 단계)

## 1. 모형

높이장 $h(\mathbf r)=h_1\sum_{i=1}^3\cos(\mathbf G_i\cdot\mathbf r)$, $|\mathbf G_i|=G$, $\sum\mathbf G_i=0$. 얇은 굴곡층의 자화 $\mathbf M$가 균일하다고 두면, 층 위의 자기 퍼텐셜($\mathbf H=-\nabla\psi$)은

$$\psi_{\mathbf G}=\tfrac12 h_{\mathbf G}\,e^{-Gz}\,\big(M_z-i\,\mathbf M\cdot\hat{\mathbf G}\big).$$

상자성 콜로이드의 에너지를 패턴장 1차까지 쓰면 $U=-\mu_0\chi_bV\,\mathbf H_0\cdot\mathbf h$이고, 정리하면

$$U(\mathbf r)\propto-\sum_i\mathrm{Re}\!\left[w_i\,\mu_i\,e^{-i\mathbf G_i\cdot\mathbf r}\right],\qquad
w_i=\hat H_{0z}+i\,\hat{\mathbf H}_0\cdot\hat{\mathbf G}_i,\quad \mu_i=M_z+i\,\mathbf M\cdot\hat{\mathbf G}_i .$$

구동($w_i$)과 패턴($\mu_i$)이 같은 복소 구조로 곱해진다. 높이 $z$와 전체 세기는 극소점 위치에서 빠진다(첫 고조파 범위에서 높이 무관).

패턴 자화: $\mathbf M = M_r\hat z+\chi(\kappa H_{0z}\hat z+\mathbf H_{0\parallel})$. 무차원 변수 $\rho=\chi H_0/M_r$, $\kappa=\chi_\perp/\chi_\parallel$(얇은 층이면 $\approx1/(1+\chi)$).
- $\rho=0$: 경자성(장냉각 잔류형). $\mu_i=M_r$ → $U$는 $\mathbf H_0$에 대해 홀수.
- $\rho\to\infty$: 연자성(초상자성 유도형). $\mu_i\propto w_i$ → $U\propto-\sum|w_i|^2\cos(\theta_i-2\alpha_i)$, 짝수.

## 2. 대칭: S² → RP²

연자성 패턴은 이력이 없고 $M(H)$가 홀함수이므로 $\mathbf h(\mathbf r;-\mathbf H_0)=-\mathbf h(\mathbf r;\mathbf H_0)$가 비선형까지 정확히 성립하고, $U(\mathbf r;-\hat{\mathbf H}_0)=U(\mathbf r;\hat{\mathbf H}_0)$가 된다. 자기군 6mm1′(회색군)이 되어 제어 공간은 $RP^2$이다.

**위상적 귀결:** $\pi_1(RP^2)=\mathbb Z_2$이고 변위군 $\mathbb Z^2$는 꼬임이 없으므로, $\mathbb Z_2\to\mathbb Z^2$ 준동형은 자명하다. 반바퀴 수송이 0이 아니라면, 극소점 지도 $\mathbf r^*(\hat{\mathbf H}_0)$는 $RP^2$ 전체에서 연속일 수 없다. 따라서 특이 대상의 존재가 위상적으로 강제된다.

위상 표현: 3파 지형은 진폭 $|c_i|$와 **전체 위상** $\Phi=\sum_i\arg c_i$로만 모양이 정해진다(나머지 위상은 평행이동). $\Phi\equiv\pi$이면 반전 대칭 지형이 된다(B/C 축퇴 계열).
- 경자성: 남극에서 $\Phi=3\pi\equiv\pi$ → 벌집 B/C 쌍이 축퇴. 기울임에 따른 축퇴 해소는 $\sum_i a_i=0$ 때문에 1차가 없고 3차($\propto\cos3\gamma$)부터 시작한다. 그래서 넓은 쌍안정 모자가 생긴다($\beta\gtrsim115$–$125°$).
- 연자성: 양 극 모두 $\Phi=0$(원뿔 끝 A 자리). 적도에서 $c_i=-a_i^2$가 모두 실수라 $\Phi=\pi$가 된다.

## 3. 결과

**(a) 대칭 위도(정확한 식).** 혼합 경우 $c_i\propto(\hat H_{0z}+ia_i)\big(\kappa\hat H_{0z}+\rho^{-1}+ia_i\big)$의 모든 $c_i$가 동시에 실수가 되는 조건은

$$\cos\beta^*=-\frac{1}{(1+\kappa)\rho}\qquad(\text{모든 }\gamma)$$

이고, 그때 $c_i=-(\cos^2\beta^*+\sin^2\beta^*\cos^2(\gamma-\gamma_i))\equiv-q_i$이다. 연자성 극한에서는 이 위도가 적도가 된다.

**(b) 렌즈(점 모양 특이 대상).** 그 위도 위에서 반전 대칭 극소점(가장 큰 두 $q$에서 $\theta=\pi$)이 안정할 조건은 Hessian 행렬식 $\det=\tfrac34(h_1h_2+h_2h_3+h_3h_1)$에서

$$\frac1{q_l}>\frac1{q_j}+\frac1{q_k}\qquad(q_l:\text{최소}).$$

이 조건이 깨지는 $|\gamma-60°k|<\gamma_c$ 구간에서 극소점이 반전 쌍으로 갈라진다(초임계 갈퀴). 위도를 벗어나면 cusp로 닫히는 얇은 렌즈가 된다.
- 연자성 극한: $\tan\gamma_c=s/\sqrt3$, $(1-s^2)^2=16s$ → $\gamma_c=2.051°\approx1/(16\sqrt3)$ rad.
- $\rho$가 유한하면 $\gamma_c$가 커진다($\rho=1.2$: 5.80°, $\rho=3$: 2.48°). 수치(5.75°, 2.4°)와 일치한다.
- $\cos^2\beta^*>3/7$이면 렌즈들이 합쳐져 고리가 된다($\kappa=1$에서 $\rho<0.764$).
- $RP^2$에서는 적도 위의 6개 렌즈가 대척 쌍으로 묶여 **3개의 점 모양 대상**이 된다.

**(c) 수송(과감쇠 단열 추적, 수치).**
- 연직면 회전(대원) 한 바퀴에 경자성은 격자벡터 1개, 연자성은 2개를 옮긴다. 연자성은 반바퀴($\hat{\mathbf H}_0\to-\hat{\mathbf H}_0$, $RP^2$에서 닫힌 고리)마다 1개다. 방향은 회전면 방위각의 60° 구간(경계 0°, 60°, 120°)으로 정해진다.
- 연자성: 렌즈 하나를 감는 작은 고리(반지름 4–10°)가 최근접 벡터 하나를 옮긴다(γ=0°: $-\mathbf a_2$, 60°: $\mathbf a_1-\mathbf a_2$, 120°: $\mathbf a_1$). 방향을 뒤집으면 부호도 뒤집힌다. 렌즈를 감지 않는 고리(γ=30°)는 수송하지 않는다. 고리가 쌍안정 영역을 지나지 않으므로 **도약 없는 매끄러운 펌프**다.
- 경자성: 같은 크기의 작은 고리로는 어디서도 수송이 없다. 수송은 쌍안정 모자를 가로지르는 고리(울타리를 건너며 도약)에서만 생긴다.
- 관계식: 반바퀴 수송 $2\mathbf D(g)$는 세 렌즈 고리 수송의 부호 붙은 합과 같다($RP^2$의 비가향성 때문에 부호 하나가 뒤집힌다). 예: $2\mathbf a_1=+\mathbf a_2+(\mathbf a_1-\mathbf a_2)+\mathbf a_1$.

**(d) 전이: $\rho\kappa=1$ (정확).** 회전당 수송은 $\rho\kappa=\chi_\perp H_0/M_r=1$에서 1에서 2로 계단처럼 뛴다($\kappa=1$과 0.6 모두 확인). 이 점에서는 남극에서 패턴 자화가 0이 된다($\mu_i=0$ for all $i$). 지형 전체가 평평해지는 "틈 닫힘"을 거쳐야 위상 클래스가 바뀐다. 따라서 **부분 잔류 패턴에서는 구동장 세기 $H_0$만으로 수송 클래스를 바꿀 수 있다.**

## 4. 실험 신호 (제안용)
1. 연직면 회전장으로 구동할 때 회전당 변위가 1격자(장냉각 잔류형)인지 2격자(유도형)인지.
2. 부분 잔류 시료에서 $H_0=M_r/\chi_\perp$을 넘으면 회전당 변위가 1에서 2로 정수 도약한다.
3. 유도형 시료에서는 면내 방향 γ=60°k 근처를 감는 작은 원뿔 고리가 히스테리시스 없이 수송한다(렌즈 폭 약 2°, 고리 반지름은 수 도면 충분).

## 5. 2단계: 전위, 반자성 콜로이드, 견고성 (2026-12-13)

### 5.1 전위 = 양자화된 위상적 흡입구/방출구
**해석.** 진폭방정식 표준형으로 전위를 넣는다: $\theta_i=\mathbf G_i\cdot\mathbf r+n_i\varphi(\mathbf r)$, $n_i=\mathbf G_i\cdot\mathbf b/2\pi$ ($\sum n_i=0$이므로 penta–hepta 쌍). $n_i\neq0$인 파동만 핵에서 진폭이 0이 된다.
- 고리 하나가 입자를 격자벡터 $\mathbf D$만큼 옮기면, $\mathbf D$에 수직인 역격자 $\mathbf K$의 위상 $\Theta_{\mathbf K}=\mathbf K\cdot\mathbf r+(\mathbf K\cdot\mathbf b/2\pi)\varphi$는 보존된다. 입자는 이 위상의 등위선을 따라 흐른다.
- $\mathbf K\cdot\mathbf b\neq0$이면 등위선 하나가 핵에서 끝난다(여분의 반행). 그 반행이 상류에 있으면 핵은 흡입구, 하류에 있으면 방출구가 된다.
- 고리당 핵에 쌓이는 입자 수(점유율 1일 때):
$$\frac{dN_{\rm core}}{d(\text{loop})}=\frac{(\mathbf b\times\mathbf D)\cdot\hat z}{A_c}\in\mathbb Z .$$
- 점유율이 $f$이면 $f$배. $\mathbf D\parallel\mathbf b$이면 0(투명). 이 결론은 패턴 기하만 쓰므로 경자성·연자성 어느 쪽에도 성립한다.

**수치**(연자성, $\mathbf b=\mathbf a_1$, 약 815개 입자, 상호작용 없음, 렌즈 고리 12회): 핵 반경 $a$ 안의 입자 수는 다음과 같다.
- $\mathbf D=+\mathbf a_2$: 4→16, 정확히 고리당 +1.
- $\mathbf D=\mathbf a_2-\mathbf a_1$: 3→15, 고리당 +1.
- 역방향 두 경우: 방출구(즉시 감소한 뒤 일정).
- $\mathbf D=\pm\mathbf a_1\parallel\mathbf b$: 3으로 그대로.
- 여섯 경우 모두 예측 부호 $(\mathbf b\times\mathbf D)/A_c$와 일치한다.

**제안: Burgers 벡터 분광.** 렌즈 고리 세 개의 $\mathbf D\in\{\mathbf a_1,\mathbf a_2,\mathbf a_2-\mathbf a_1\}$에 대해, 1차 Burgers 벡터 6개는 각각 (투명 하나, ±1 둘)의 고유한 부호 패턴을 준다. 따라서 어느 고리에서 입자가 쌓이고 어느 고리에서 투명한지로 다결정 속 각 전위의 $\mathbf b$를 읽어낼 수 있다.

### 5.2 반자성 콜로이드: $c_i\to-c_i$ ⇒ $\Phi\to\Phi+\pi$
상자성·반자성 교환은 축퇴 위상 집합 $\{\Phi\equiv\pi\}$와 $\{\Phi\equiv0\}$을 서로 바꾼다.
- 연자성·반자성: 적도 렌즈가 사라지고(적도에서 A 자리 유일), 특이 집합이 극 주변의 쌍안정 모자로 옮겨간다($RP^2$에서는 N≡S이므로 하나).
- 수치: 렌즈 고리는 수송하지 않는다. 반바퀴는 정상상태에서 대략 격자벡터 1개를 옮기지만, 벌집 부격자 사이의 도약(1/3 분수 변위)이 섞인다. 즉 경자성–상자성과 같은 "이력형" 부류이고, 매끄러운 점 대상 펌프는 연자성–상자성 조합에만 있다.

### 5.3 견고성
- **$|\mathbf h|^2$ 항**(패턴장/구동장 $\varepsilon$ = 0.05, 0.3, 0.6): 반바퀴 수송 1격자, 렌즈 고리 수송 벡터 모두 그대로다. $\varepsilon$에 대해 짝수인 대칭($\mathbf h$가 $\mathbf H_0$에 홀수)이 유지되기 때문이다.
- **2차 고조파**(높이 2차 껍질 가중 $\eta=0.3$): 렌즈는 여전히 적도 γ=0°, 60° 위에 있고 수송 벡터도 같다. 다만 폭이 12–20° 사이로 커진다(반지름 6°·12° 고리는 렌즈 안쪽이라 수송 0, 20° 고리는 수송 1). 위상 구조는 유지되고 크기만 고조파 함량에 의존한다. 연자성에서 C₂z·T가 β→π−β 거울이므로 고립 렌즈는 대칭상 적도에 묶인다.
- **$\rho\kappa=1$ 전이**($\varepsilon=\eta=0.3$): ρ=0.9에서 회전당 1, ρ=1.1에서 2로 그대로다(남극의 패턴 영점은 고조파와 무관하게 정확).

## 6. 한계와 다음 단계
- 첫 고조파와 선형 $|\mathbf h|\ll H_0$ 근사다. $|\mathbf h|^2$ 항(∝$e^{-2Gz}$)과 고조파는 렌즈 위치와 폭을 바꿀 수 있지만, 대칭 논증(S²/RP², $\rho\kappa=1$ 전이)은 바뀌지 않는다.
- 실제 잔류 입자 집합은 보자력과 이력을 가지므로, 선형 모형의 $\rho\kappa=1$은 보자력이 작을 때의 이상화다.
- 경자성 극한의 울타리 구조가 Bayreuth(Loehr et al. 2016) 육각 패턴 결과와 정확히 대응하는지는 원문과 대조해야 한다.
- (i)–(iii)은 5절에서 수행했다. 남은 것: 입자 간 배제부피로 흡입 속도가 포화되는 양상, 결정립계(전위 배열)에서의 흐름, 렌즈 폭의 고조파 의존 해석식, 냉각 속도–전위 밀도(Kibble–Zurek)와 수송 효율의 연결.

코드: GitHub `cywon-commits/rosensweig-frozen-transport` (src/frt: 모형·수송·렌즈 해석식, scripts/01–05: 그림과 결과표 재현).
