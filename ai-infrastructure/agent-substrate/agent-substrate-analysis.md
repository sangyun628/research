# Agent Substrate 코드 레벨 분석 — 에이전트 프레임워크가 아닌 "에이전트 실행 런타임"

> **대상**: https://github.com/agent-substrate/substrate (commit `7319f1af`, v1.0.1 · 2026-11-20)
> **분석 시점**: 2026-11
> **핵심 정의**: K8s 위에서 **수많은 상태 있는(stateful) 에이전트를 gVisor·microVM 샌드박스에 격리**하고, 쉬고 있는 에이전트는 **메모리째 스냅샷으로 내렸다가 요청이 오면 아무 워커 Pod에나 복원**하는 실행 런타임(오케스트레이터)
> **주체**: Google Cloud 주도. KubeCon NA 2026에서 gVisor와 함께 **CNCF Sandbox 기부 발표**
> **라이선스·언어**: Apache-2.0 · Go 1.27 (vendor 제외 약 45만 줄, 생성 코드 포함) · gRPC/Protobuf · Envoy · PostgreSQL · OpenFGA
> **관련 문서**: [Google AX 분석](../../ai-agents/ax/analysis.md) (Substrate 위의 분산 에이전트 런타임) · [Kagent 분석](../../kubernetes/kagent/kagent-analysis.md) (Substrate를 실행 계층으로 채택) · [Agno 분석](../../ai-agents/agno/README.md)

---

## TL;DR — 질문에 대한 답

**Agent Substrate는 에이전트를 "만드는" 도구가 아니라, 만든 에이전트를 "돌리는" 인프라다.**

| 질문 | Strands · LangChain · Agno · CrewAI | Agent Substrate |
|---|---|---|
| 무엇을 다루나 | LLM 호출 루프, 프롬프트, 도구, 메모리, 멀티에이전트 협업 | 프로세스, 샌드박스, 스케줄링, 스냅샷, 네트워크, 신원(identity) |
| 결과물 | Python·TS **라이브러리** (`import` 해서 씀) | K8s 위 **컨트롤 플레인 + 노드 데몬 + 네트워크 스택** |
| LLM을 호출하나 | 한다 (모델 provider 추상화가 핵심) | **안 한다**. LLM이라는 개념이 코드에 없다 |
| 에이전트 코드를 바꿔야 하나 | 프레임워크 API로 작성 | 안 바꿔도 됨. **OCI 이미지면 아무거나** (LangChain·ADK·Claude Code·MCP 서버) |
| 상태 보존 방식 | 앱 레벨 직렬화 (LangGraph checkpointer, Strands SessionManager 등) | **OS 레벨 스냅샷** — 프로세스 RAM + 파일시스템을 통째로 (앱은 모름) |
| 보안 경계 | 대개 없음 (에이전트·도구가 같은 프로세스·같은 커널) | 액터마다 gVisor/microVM, default-deny 네트워크, **샌드박스 안에 비밀키 없음** |

즉 경쟁 관계가 아니라 **위아래 레이어**다. 실제 경쟁·비교 대상은 프레임워크가 아니라 **AWS Bedrock AgentCore Runtime, kubernetes-sigs/agent-sandbox, E2B·Daytona·Modal 같은 샌드박스 런타임**이다. AWS로 치면 "Strands(프레임워크)와 AgentCore Runtime(런타임)"의 관계에서 Substrate는 **AgentCore Runtime 쪽**에 해당하며, 차이는 이것이 **자체 K8s 클러스터에 직접 설치하는 오픈소스**라는 점이다.

```mermaid
flowchart TB
    subgraph L4["L4 — 에이전트 로직 (프레임워크)"]
        F1["Strands Agents"]
        F2["LangChain · LangGraph"]
        F3["Agno"]
        F4["CrewAI"]
        F5["Google ADK"]
    end
    subgraph L3["L3 — 하니스 · 에이전트 런타임 (언제 깨우고 언제 재울지)"]
        H1["Google AX"]
        H2["kagent"]
        H3["Claude Code · Codex 래퍼"]
    end
    subgraph L2["L2 — 실행 기반 (Agent Substrate)"]
        S1["격리 — gVisor · microVM"]
        S2["Actor ↔ Worker 다중화 · 스냅샷"]
        S3["신원 · Egress 정책 · 크리덴셜 주입"]
    end
    subgraph L1["L1 — 인프라"]
        K["Kubernetes — Pod · Deployment · 오토스케일"]
    end
    L4 -->|"OCI 이미지로 패키징"| L3
    L3 -->|"Create · Resume · Suspend gRPC"| L2
    L2 -->|"WorkerPool → Deployment"| L1
```

---

## 1. 프로젝트 개요

### 1.1 해결하려는 문제

에이전트 워크로드는 일반 웹 서비스와 모양이 다르다.

- **대부분의 시간이 대기다.** LLM 응답, 도구 호출, 사람 승인을 기다린다. Google 발표 기준 인터랙티브 시간의 90~95%가 대기다.
- **신뢰할 수 없는 코드를 돌린다.** 모델이 생성한 셸 명령·코드를 실행하고 prompt injection을 당할 수 있다. 커널을 공유하는 일반 Linux 컨테이너로는 부족하다.
- **단일 테넌트 인스턴스가 엄청나게 많다.** 사용자·세션마다 하나씩, 수백만 개 규모다.

이걸 K8s Pod 그대로 매핑하면 문제가 생긴다 (`docs/concepts/architecture.md` "Why do we need a specialized control plane").

| K8s의 한계 | 결과 |
|---|---|
| Idle Pod도 CPU·메모리·Pod 슬롯을 점유한다 | 노는 에이전트에 비용을 계속 낸다 |
| kube-apiserver·etcd는 수백만 개 리소스와 대량 쓰기에 맞지 않는다 | RL·벤치마크 규모에서 컨트롤 플레인이 무너진다 |
| Pod 기동은 스케줄러 수렴, 이미지 pull 등으로 수 초가 걸린다 | 수 ms~수 초짜리 작업에 수용 불가 (scale-to-zero면 20초 이상) |
| PersistentVolume은 수백만 개의 빠른 attach·detach용이 아니다 | 상태 관리가 어렵다 |

### 1.2 해법 한 줄 요약

> **"많은 Actor(에이전트 인스턴스)를 적은 Worker(미리 띄워둔 Pod)에 다중화한다."**
> 쉬는 Actor는 스냅샷으로 내리고, 요청이 오면 아무 빈 Worker에 복원한다 (README의 표현으로 "Actor Teleport"). K8s는 Worker Pod 프로비저닝 같은 **저빈도 작업**에만 쓰고, Actor 생명주기 같은 **고빈도·저지연 작업**은 전용 컨트롤 플레인(PostgreSQL 기반)이 처리한다.

### 1.3 탄생 배경 · 현황

- 2026-05 레포 공개, GKE 블로그에서 "Agent Sandbox on GKE GA + Agent Substrate 프리뷰"로 첫 소개.
- 2026-09 GKE 정식 제공 (비프로덕션은 전체 공개, 프로덕션 GA 지원은 allowlist).
- 2026-11-05 **v1.0.0** ("Fully armed and operational"), KubeCon NA에서 CNCF Sandbox 기부 발표. 공개 API·CLI·설정 포맷은 이후 major 버전 전까지 호환을 약속한다.
- 생태계: **Google AX**(Agent Executor)가 하니스로, **kagent**(CNCF Sandbox)가 실행 계층으로 Substrate를 쓴다. Nous Research(Hermes Agent)가 디자인 파트너다. GitHub 스타는 약 8.4K.
- 내부 prefix인 `ate`는 원래 *Agent Task / Execution Engine*의 약자다 (`ate-system`, `kubectl-ate`, `atelet` 등).

---

## 2. 핵심 특징 및 차별점

| 특징 | 내용 | 코드·문서 근거 |
|---|---|---|
| **항상 샌드박스** | 모든 Actor는 gVisor(`runsc`) 또는 Cloud Hypervisor microVM 안에서 돈다. **일반 컨테이너는 지원하지 않는다** | `cmd/ateworker-gvisor`, `cmd/ateworker-microvm` |
| **메모리 포함 스냅샷** | 프로세스 트리 + RAM + rootfs 변경분 + 볼륨을 스냅샷해 GCS·S3에 저장 | `runsc checkpoint/restore`, CH `userfaultfd` 지연 페이징 |
| **Golden Snapshot** | 템플릿을 만들 때 한 번 부팅해서 스냅샷을 떠두고, 새 Actor는 cold boot 대신 거기서 복원 | `template_reconciler.go` |
| **10~30배 오버서브스크립션** | 250개 Actor를 Pod 8개에 다중화하는 데모 | README demo |
| **요청 기반 자동 Resume** | 라우터가 `ate-target-actor` 헤더를 보고 꺼져 있는 Actor를 깨운 뒤 요청을 전달 | `atenet-router` (Envoy + ext_proc) |
| **샌드박스 내 크리덴셜 0** | API 키는 egress 게이트웨이가 **샌드박스 밖에서** 헤더에 주입. Actor는 placeholder만 보냄 | `atenet-egress`, credprovider API |
| **Actor별 암호학적 신원** | 활성 Actor마다 단기 SPIFFE X.509 인증서. 필요하면 Actor JWT 발급 (외부 IdP와 federation 가능) | `ate-idp-server`, `MintActorJwt` |
| **프레임워크 비종속** | OCI 이미지면 무엇이든. ADK·LangChain·Claude Code·Codex·MCP 서버를 SDK 변경 없이 호스팅 | README "Framework Agnostic" |

**프레임워크 대비 가장 큰 차별점**은 상태를 저장하는 *층위*다. LangGraph checkpointer는 그래프 상태(메시지 리스트 등)를 직렬화해 DB에 넣는다. 그래서 프레임워크가 직렬화 방법을 알아야 하고, 열린 파일·자식 프로세스·`pip install`한 패키지 같은 상태는 남지 않는다. Substrate는 **프로세스를 통째로 얼린다.** Claude Code처럼 체크포인트 API가 없는 CLI 도구도, 셸에서 설치한 패키지와 띄워둔 dev server까지 그대로 살아 돌아온다.

---

## 3. 아키텍처 분석

### 3.1 전체 구조

```mermaid
flowchart LR
    Client["Client · 상위 시스템 (하니스)"]
    subgraph CP["Control Plane — ate-system"]
        API["ate-api-server (ateapi)<br/>gRPC · Scheduler · Workflow · OpenFGA"]
        PG[("PostgreSQL<br/>Actor · Worker · Template 레코드")]
        CTRL["atecontroller<br/>WorkerPool CRD → Deployment"]
        IDP["ate-idp-server<br/>Actor JWT 검증 키"]
    end
    subgraph NET["Networking — atenet"]
        RT["atenet-router<br/>Envoy + ext_proc"]
        EG["atenet-egress<br/>정책 · 크리덴셜 주입"]
    end
    subgraph NODE["Node"]
        ATL["atelet (DaemonSet)<br/>이미지 · OCI 번들 · 스냅샷 이동"]
        subgraph WP["Worker Pod"]
            AW["ateworker + atunnel"]
            A1["Actor 1 — gVisor"]
            A2["Actor 2 — gVisor"]
        end
    end
    OBJ[("Object Storage<br/>GCS · S3 스냅샷")]
    CRED["Credential Provider<br/>(Secret Store)"]
    UP["외부 API · LLM"]

    Client -->|"HTTP + ate-target-actor"| RT
    Client -->|"kubectl-ate · gRPC"| API
    RT -->|"ResumeActor"| API
    API --- PG
    API -->|"Restore · Checkpoint"| ATL
    ATL -->|"RunWorkload · RestoreWorkload"| AW
    ATL <-->|"objectstore-plugin"| OBJ
    RT -->|"mTLS CONNECT 8443"| AW
    AW --> A1
    AW --> A2
    A1 -->|"egress 터널"| EG
    EG -->|"크리덴셜 조회"| CRED
    EG --> UP
```

| 컴포넌트 | 바이너리 | 역할 |
|---|---|---|
| Control Plane | `cmd/ateapi` | Actor 생명주기, 스케줄링, 스냅샷 조율. PostgreSQL 기반. mTLS+OIDC 인증, atespace 단위 OpenFGA 인가 |
| CRD 컨트롤러 | `cmd/atecontroller` | `WorkerPool`을 K8s `Deployment`로 reconcile |
| 노드 슈퍼바이저 | `cmd/atelet` | 이미지 pull, OCI 번들 조립, 스냅샷 업·다운로드, 샌드박스 바이너리 캐시 |
| 워커 | `cmd/ateworker-gvisor` · `cmd/ateworker-microvm` | Worker Pod 안에서 `runsc`나 Kata + Cloud Hypervisor를 구동. Pod 수명과 Actor 프로세스 수명을 분리 |
| 네트워크 | `cmd/atenet` | Envoy 라우터(ingress·resume 트리거), egress 게이트웨이 |
| 신원 | `cmd/ate-idp-server` · `cmd/podcertcontroller` | Actor JWT 검증용 OIDC discovery, 컴포넌트 간 mTLS용 Pod 인증서 |
| CLI | `cmd/kubectl-ate` | `create actor`, `suspend`, `proxy`, `revert` 등 |

### 3.2 리소스 모델 — "선언형은 K8s, 동적 상태는 DB"

| 구분 | 리소스 | 저장소 | 이유 |
|---|---|---|---|
| 인프라 설정 | `WorkerPool`, `SandboxConfig` | **K8s CRD** (etcd) | 플랫폼 팀이 익숙한 RBAC·감사·정책을 그대로 적용 |
| 워크로드 정의 | `ActorTemplate` (불변), `Atespace`, `Tag` | **ateapi DB** | K8s 객체가 아니다. ateapi가 자체 인증·인가 |
| 고빈도 상태 | `Actor`, `Worker`, `ActorAssignment` | **PostgreSQL** | 초당 수천 건 업데이트와 원자적 할당. etcd의 eventual consistency를 우회 |

- **Atespace**는 K8s namespace와 별개인 전역 격리 단위다. Actor 주소는 `(atespace, name)`이다.
- **ActorTemplate**은 Pod 템플릿과 비슷하지만 체크포인트 가능한 워크로드를 정의한다. 컨테이너 이미지, `resources.limits`, `wakeupProbe`, `volumes`, `snapshotConfig.preferredFidelity`를 담는다. 수정하지 않고 새 버전을 만든다.

### 3.3 Actor 생명주기

```mermaid
stateDiagram-v2
    [*] --> SUSPENDED : CreateActor
    SUSPENDED --> RESUMING : ResumeActor
    RESUMING --> RUNNING : restore 또는 boot 완료
    RESUMING --> CRASHED : wakeupProbe 타임아웃
    RUNNING --> SUSPENDING : SuspendActor
    SUSPENDING --> SUSPENDED : checkpoint 완료
    RUNNING --> CRASHED : 샌드박스 사망
    CRASHED --> SUSPENDED : RevertActor
    SUSPENDED --> [*] : DeleteActor
```

Actor는 **SUSPENDED 상태로 태어난다** (`CreateActor`). 처음 요청이 올 때 템플릿의 Golden Snapshot에서 복원되고, 이후에는 자기 Last Snapshot에서 복원된다.

### 3.4 요청 → Resume 데이터 흐름

```mermaid
sequenceDiagram
    actor C as Client
    participant R as atenet-router
    participant API as ate-api-server
    participant DB as PostgreSQL
    participant L as atelet
    participant W as ateworker · atunnel
    participant A as Actor

    C->>R: HTTP 요청 (ate-target-actor = atespace/actor)
    R->>API: ResumeActor (ext_proc)
    API->>DB: GetActor — RUNNING이면 즉시 반환
    API->>DB: 분산 lease 획득
    API->>API: Scheduler — 워커 2개 랜덤 샘플 중 덜 바쁜 쪽
    API->>L: Restore (golden 또는 last snapshot)
    L->>W: RestoreWorkload
    W->>A: runsc restore 또는 CH restore
    W->>A: wakeupProbe 1ms 폴링, 200 OK 대기
    API->>DB: state = RUNNING, worker IP 기록
    API-->>R: worker assignment
    R->>W: mTLS CONNECT 터널
    W->>A: 요청 전달 (veth)
    A-->>C: 응답
```

### 3.5 Suspend와 스냅샷 계층

스냅샷 fidelity 3단계는 누적 구조다 (`ActorTemplate.snapshotConfig.preferredFidelity`).

| Fidelity | 담는 것 | Resume 방식 | 용도 |
|---|---|---|---|
| `VOLUMES` | `DurableDir` 볼륨만 | 이미지에서 cold boot 후 볼륨 복원 | 앱 데이터만 싸게 보존 |
| `ROOTFS` | + 컨테이너 rootfs 변경분 | cold boot, rootfs 쓰기분 복원 | `apt install` 결과는 남기고 메모리는 버림 |
| `MEMORY` (기본) | + 프로세스 트리와 RAM | **hot resume** (실행 중이던 그 상태로) | 에이전트 세션 그대로 이어가기 |

- **Durability**: 기본값은 비동기다. 로컬 체크포인트만 쓰고 바로 반환하며, `atelet`이 백그라운드로 업로드한다. `DURABILITY_MODE_SYNCHRONOUS`는 업로드까지 끝내고 반환한다. 비동기는 업로드 전에 노드가 죽으면 상태를 잃는다.
- **Locality**: Suspend 후 일정 시간(`--snapshot-detach-delay`) 동안 스냅샷을 노드 로컬에 두고, 같은 노드로 Resume하면 object store를 거치지 않는다. 스케줄러는 `RequiredNodes` 제약으로 이를 활용한다.
- **Tag**: 스냅샷의 불변 별칭이다. 자체 사본을 가지므로 원본 Actor가 지워져도 남고, 다른 atespace에 publish할 수 있다. "환경 세팅 끝난 상태"를 템플릿처럼 배포하는 용도다.
- **Suspend 트리거는 하니스 몫이다**: core에는 idle 타이머 기반 자동 suspend 정책이 없다. 문서에 *"Substrate does not suspend the actor for you"*라고 명시돼 있다. 워커가 idle 신호를 보고 suspend를 **요청**하는 경로(`RequestActorSuspend`: worker → atelet → ateapi)는 있지만, 실행 여부는 컨트롤 플레인이 결정한다. Claude Code 데모도 대시보드가 task 종료 시점에 직접 `SuspendActor`를 부른다.

---

## 4. 기술 스택

| 영역 | 기술 |
|---|---|
| 언어 | Go 1.27 (서버·CLI 전부). 워크로드는 언어 무관 |
| API | gRPC + Protobuf (`api/ateapi/v1/ateapi.proto`), Buf, K8s declarative validation 생성 코드 |
| 상태 저장소 | PostgreSQL (`Masterminds/squirrel` 쿼리 빌더, outbox 패턴) |
| 인가 | OpenFGA 모델 내장 (`cmd/ateapi/internal/authz/model.fga`) |
| 샌드박스 | gVisor `runsc` (checkpoint, restore, fscheckpoint), Kata Containers + Cloud Hypervisor (`userfaultfd` 지연 페이징, virtio-fs) |
| 네트워크 | Envoy (`go-control-plane`, ext_proc), mTLS CONNECT 터널, netns·veth |
| 신원 | SPIFFE X.509, 자체 JWT 발급자 + OIDC discovery |
| 스토리지 | GCS · S3 (`objectstore-plugin` 사이드카, Unix socket gRPC), CSI 외부 볼륨 (Preview) |
| 관측 | OpenTelemetry metrics·logs·traces, OTel Weaver 메트릭 레지스트리 |
| 빌드·배포 | `ko` (Go 이미지 빌드), `cmd/ate-setup` 설치기, kind (로컬), GKE 설치기 (`substrate-gke`) |

---

## 5. 핵심 코드 분석

### 5.1 모듈 구조

```
api/            ateapi(v1) · credprovider · objectstore gRPC + K8s CRD 타입
cmd/
  ateapi/internal/
    controlapi/   workflow_resume.go · workflow_suspend.go · workflow_revert.go · template_reconciler.go
    scheduling/   scheduling.go — 워커 선택
    store/atepg/  PostgreSQL 구현 (actor · worker_assignment · tag · outbox)
    authz/        OpenFGA 모델 · 인가 레지스트리
  atelet/         노드 슈퍼바이저
  ateworker-gvisor/  runsc.go — checkpoint·restore·fscheckpoint 인자 조립
  ateworker-microvm/internal/ch/  Cloud Hypervisor 제어, prefault, restore fds
  atenet/internal/router/  Envoy xDS + ext_proc
internal/       ateworker/suspend · wakeupprobe · snapshotcache · egresspolicy · netns · actoridjwt …
```

설계 원칙 하나가 `AGENTS.md`에 박혀 있다. **atelet과 worker 런타임은 서로를 모른다.** 공유하는 것은 `internal/proto/ateworkerpb`와 `internal/nodepath`뿐이다. atelet을 워커보다 먼저 롤링 업그레이드하기 위한 결정이다.

### 5.2 Resume 워크플로 — 멱등·재진입 가능

`cmd/ateapi/internal/controlapi/workflow_resume.go`의 `ResumeActor`는 단계별 `ensure*` 함수의 체인이다.

```go
// Routed requests call ResumeActor even when the actor is already running.
// Read before taking the distributed lease so that hot-path checks do not
// upsert and delete a PostgreSQL lease row.
actor, err = w.store.GetActor(ctx, actorRef)
if wasRunning = actor.GetStatus().GetState() == ACTOR_STATE_RUNNING; wasRunning {
    return actor, false, nil
}
leaseCtx, lease, err := w.acquireActorLease(ctx, actorRef)
...
w.ensureVolumesCreated(...)      // 볼륨 생성
w.ensureWorkerAssigned(...)      // 스케줄링 + 할당 (노드가 꽉 차면 detachFromFullNode 후 재시도)
w.ensureVolumesAttached(...)     // CSI attach
w.ensureAteletRestored(...)      // atelet에 복원 지시
w.finalizeRunning(...)           // RUNNING 확정
```

- **핫패스 최적화**: 라우터는 **요청마다** `ResumeActor`를 부른다. 그래서 이미 RUNNING이면 lease를 잡지 않고 바로 반환한다. 메트릭도 이 no-op 경우는 기록하지 않는다. 기록하면 라우터 QPS만큼 샘플이 쌓여 cold resume 지연이 묻히기 때문이다.
- **멱등성**: 영속된 Actor 레코드만 보고 진행도를 판단한다. 중간에 죽은 워크플로를 다시 실행하면 완료된 단계는 건너뛴다.
- **동시성 제어**: Actor 단위 분산 lease는 PostgreSQL 행으로 구현된다. Resume, Suspend, Delete가 경합하면 하나만 진행된다.

### 5.3 스케줄러 — Power of Two Choices

`cmd/ateapi/internal/scheduling/scheduling.go`는 의도적으로 단순하다.

1. **필터** (`Applies`): Worker가 `ACTIVE`인지, 스냅샷의 sandbox class와 같은지(절대 완화하지 않음), 스냅샷 런타임 버전을 복원할 수 있는지, 템플릿·Actor label selector를 모두 만족하는지, 로컬 스냅샷이 있는 노드(`RequiredNodes`)인지 확인한다.
2. **용량** (`Booking` → `checkRoom`): Actor 슬롯과 CPU·메모리를 모든 차원에서 확인한다.
3. **선택**: 후보 중 **2개를 랜덤 샘플링**해서 덜 바쁜 쪽을 고른다. 부하는 슬롯 사용률과 컴퓨트 사용률 중 큰 값이다.

전역 최적화 대신 P2C를 쓴 이유는 주석에 있다. *"Spreading across the warm pool avoids hotspots until autoscaling reclaims idle workers."* 초당 수백 건의 활성화를 lock 없는 워커 캐시(`workercache`)로 처리하려는 설계다. 런타임 버전이 맞는 워커가 없으면 `ROOTFS`로 강등해 기본 런타임에서 cold boot하는 fallback(`canRelaxRuntime`)도 있다.

### 5.4 Wakeup Probe — 1ms 폴링

`internal/wakeupprobe`는 복원 직후 컨테이너 HTTP 서버가 열렸는지를 **1ms 간격**으로 폴링한다. 서버가 아직 안 떴으면 커널이 마이크로초 단위로 RST를 돌려주므로 폴링 비용이 거의 없다. `ResumeActor`는 모든 `wakeupProbe`가 200을 줄 때까지 블록한다(기본 30초). 시간을 넘기면 `CRASHED`가 된다. 덕분에 "Resume 성공 = 요청을 받을 수 있음"이 보장된다.

### 5.5 샌드박스별 체크포인트 구현

| | gVisor (`ateworker-gvisor`) | microVM (`ateworker-microvm`) |
|---|---|---|
| 격리 | 사용자 공간 커널 (Sentry) | 하드웨어 가상화 (Kata guest + Cloud Hypervisor) |
| MEMORY 스냅샷 | `runsc checkpoint`로 프로세스 트리 저장 | VM 메모리 스냅샷 |
| 복원 | `runsc restore` | **`userfaultfd` 지연 페이징**. 필요한 페이지만 그때그때 로드 |
| FS 스냅샷 | `runsc fscheckpoint`로 `fs/`·`rootfs/` 번들 분리 | 호스트에서 overlay 조립 (RO 이미지 + Actor별 upper), virtio-fs로 공유, upper를 tar로 저장 |
| 제약 | `--allow-connected-on-save`를 지원하는 `runsc` 필요 | x86 + nested virtualization 필요 |

스냅샷에는 찍힌 런타임 버전이 기록된다. MEMORY 복원은 그 버전을 제공하는 워커에서만 일어나므로 런타임을 업그레이드해도 복원이 재현된다.

### 5.6 Egress 크리덴셜 주입 — "털어갈 게 없게"

```mermaid
flowchart LR
    A["Actor<br/>Authorization = placeholder"] -->|"egress 터널"| G["atenet-egress<br/>EgressPolicy 판정"]
    G -->|"replaceHeaders — credentialUri"| P["Credential Provider"]
    P -->|"인가 후 조회"| S[("Secret Store")]
    G -->|"actorJwt"| API["ateapi — JWT 발급"]
    G -->|"실제 키로 치환 후 새 TLS"| U["Upstream API"]
```

- HTTPS는 게이트웨이가 TLS를 종료(MITM)한 뒤 다시 맺는다. Actor는 projected trust bundle로 게이트웨이 CA를 신뢰해야 한다.
- 비밀 저장소에 접근하는 것은 **credential provider뿐**이다. 게이트웨이도 저장된 비밀을 직접 읽지 않는다.
- Actor 프로세스 메모리에 키가 없으므로 **MEMORY 스냅샷에도 키가 남지 않는다.** 메모리를 통째로 object storage에 쓰는 시스템에서 이 설계가 중요한 이유다.
- 정책 집행 지점(PEP)은 교체할 수 있다. 자체 DLP, prompt injection 스캐너, IAM 엔진을 샌드박스 밖에 붙일 수 있다 (`docs/security/extensibility.md`).
- 한계: 주입은 **헤더 치환** 방식이고, 현재 코드에 AWS SigV4 서명 지원은 없다. Bedrock 같은 SigV4 API를 부르려면 별도 서명 프록시가 필요하다.

---

## 6. API 및 인터페이스

### 6.1 gRPC Control API (`api/ateapi/v1/ateapi.proto`)

| 그룹 | RPC |
|---|---|
| Actor | `CreateActor` · `GetActor` · `UpdateActor` · `ListActors` · **`ResumeActor`** · **`SuspendActor`** · `RevertActor` · `DeleteActor` |
| Template·Space | `CreateActorTemplate` · `ListActorTemplates` · `CreateAtespace` … |
| 스냅샷 | `CreateTag` · `GetTag` · `ListTags` · `UpdateTag` · `DeleteTag` |
| 보안 | `Create/Update/DeleteActorEgressPolicy` · `MintActorJwt` · Global·Atespace AccessPolicy |
| Worker | `ListWorkers` · `DrainWorker` · `MarkWorkerAvailable/Unavailable` … |
| 내부 (atelet → ateapi) | `RegisterWorker` · `RequestActorSuspend` · `ReportActorSnapshotState` · `ReportActorCrashed` · `MintWorkerActorCertificate` |

**공식 Python·TS SDK는 없다.** gRPC proto에서 직접 생성하거나 `kubectl-ate`를 쓴다. 하니스는 대개 Go(AX, kagent)로 작성된다.

### 6.2 CLI 흐름

```bash
kubectl ate create actor-template -f template.json      # Golden Snapshot 자동 생성
kubectl ate create actor my-agent-1 -a my-space --template my-agent
kubectl ate proxy actor my-agent-1 -a my-space          # localhost:8000 → router
kubectl ate suspend actor my-agent-1 -a my-space --mode=sync
kubectl ate revert actor my-agent-1 -a my-space         # CRASHED → 마지막 스냅샷
```

### 6.3 데이터 플레인

- **Ingress**: `atenet-router`로 보내면서 `ate-target-actor: <atespace>/<actor>` 헤더를 단다. `Host`는 앱이 쓰도록 남겨둔다. 80번이 아닌 포트는 `CONNECT <actor-dns>:9090` 방식을 쓰며 HTTP(S)만 지원한다.
- **Request Parking**: 풀이 포화되면 라우터가 503 대신 요청을 잡아두고 워커가 빌 때까지 기다린다.

---

## 7. 확장성 및 플러그인

| 확장점 | 방식 |
|---|---|
| Object Storage | `objectstore.v1` gRPC 사이드카. in-tree는 GCS·S3, 다른 백엔드는 플러그인 구현 |
| Credential Provider | `credprovider.v1` API. in-tree `k8s.io`(K8s Secret), 그 외는 `agent-substrate-plugins` org |
| Ingress·Egress 게이트웨이 | 교체·보강 가능한 PEP. 자체 인가·DLP 삽입 |
| Sandbox 런타임 | `SandboxConfig` CRD로 런타임 바이너리 버전 관리. 클래스별 `ateworker` 이미지 |
| 하니스 연동 | gRPC API 위에 상위 시스템을 구축 (AX `SubstrateHarness`, kagent) |
| 볼륨 | `DurableDir`, `image`(RO OCI), `external` CSI (Preview), `systemInfo` |

---

## 8. 성능 특성

| 지표 | 수치 | 성격 |
|---|---|---|
| Resume 지연 | **< 500ms** (메모리·디스크 상태 포함) | 현재 주장치 |
| 활성화 처리량 | **> 500 activations/s** | 현재 주장치 |
| 밀도 | 일반 컨테이너 대비 **10배**, 호스트당 휴면 Actor 1,000개 이상 | GKE 블로그 |
| 오버서브스크립션 | **10~30배** (데모: Actor 250개 / Pod 8개) | README |
| North Star 목표 | 활성화 p95 **100ms**, 클러스터당 **10억** Actor, **1,000/s** | 아키텍처 문서 |

모두 벤더 측정치다. `benchmarking/`에 Locust 기반 하네스와 `glutton`(RAM·디스크·FD 소비용 합성 워크로드)이 있으므로 직접 재현할 수 있다.

**알려진 제약**
- **열린 네트워크 연결은 suspend를 넘어 보존되지 않는다** (DB 세션, MCP 연결, LLM 스트리밍). Actor는 resume 후 재연결하는 코드를 갖춰야 한다. 실질적으로 "LLM 응답 대기 중"에는 suspend할 수 없고, **턴과 턴 사이**에 재워야 한다.
- GPU passthrough를 지원하지 않는다. 로컬 모델 추론이 붙은 에이전트에는 맞지 않는다.
- MEMORY 스냅샷 크기는 RAM에 비례한다. 큰 메모리를 쓰는 에이전트는 스냅샷 I/O 비용이 커진다 (전용 디스크 가이드: `docs/guides/node-storage.md`).
- 비동기 suspend는 업로드 전에 노드가 죽으면 상태를 잃는다.
- 샌드박스 1,000개 이상이면 호스트 커널 neighbor table을 튜닝해야 한다 (`gc_thresh`).

---

## 9. 배포 및 운영

- **로컬**: `hack/create-kind-cluster.sh` 실행 후 `go run ./cmd/ate-setup deploy ate-system`. Go, kubectl, docker만 있으면 되고 arm64 macOS도 지원한다.
- **GKE**: 공식 설치기(`ai-on-gke/substrate-gke`). GKE **Standard 1.37+**만 되고 Autopilot은 안 된다. Workload Identity Federation이 필요하고, Substrate 노드 풀에 GKE Sandbox를 켜면 안 된다. E2 머신 타입은 쓸 수 없다.
- **기타 K8s (EKS 등)**: 최신 stable K8s와 직전 minor 버전을 지원 대상으로 한다. S3 백엔드가 in-tree로 들어 있어 AWS에서도 구성할 수 있다. 다만 공식 설치 가이드는 kind와 GKE만 있다.
- **의존성**: PostgreSQL (프로덕션은 Cloud SQL 스케일링 가이드 참고), object storage, 노드의 gVisor·nested virt 지원.
- **운영 격리**: `--cordon-system-infra-components`로 ateapi, router, egress, postgres를 전용 노드 풀에 격리한다. Actor 폭주가 컨트롤 플레인을 굶기지 않게 하기 위해서다.
- **업그레이드**: v1.0부터 version skew 정책이 있어 롤백 가능한 업그레이드를 보장한다 (`docs/reference/version-skew-policy.md`).

---

## 10. 경쟁·비교 분석

### 10.1 에이전트 프레임워크와의 비교 (질문의 핵심)

| 항목 | **Agent Substrate** | **Strands Agents** (AWS) | **LangChain · LangGraph** | **Agno** | **CrewAI** |
|---|---|---|---|---|---|
| 레이어 | **실행 런타임** (L2) | 에이전트 SDK (L4) | 프레임워크 + 그래프 오케스트레이션 (L4) | 프레임워크 + AgentOS (L4~L3) | 역할 기반 멀티에이전트 (L4) |
| 언어 | Go. 워크로드는 무관 | Python · TS | Python · JS | Python | Python |
| 핵심 추상화 | Actor · Worker · Snapshot · Atespace | Agent · Tool · model-driven loop | Runnable · StateGraph · Node | Agent · Team · Workflow | Agent · Task · Crew · Flow |
| LLM 호출 | ❌ | ✅ | ✅ | ✅ | ✅ |
| 도구·MCP | MCP 서버를 Actor로 **호스팅** | MCP 클라이언트 내장 | 툴킷·MCP 어댑터 | 툴킷·MCP | 툴·MCP |
| 상태 보존 | **OS 레벨**: RAM + FS 스냅샷, 앱이 모름 | SessionManager (파일·S3) | Checkpointer (Postgres·SQLite 등) | DB storage·memory | memory (short·long·entity) |
| 격리 | Actor마다 gVisor·microVM | 없음 (배포처에 위임) | 없음 (E2B 등 sandbox 툴 연동) | 없음 | 코드 실행 툴만 Docker 선택 |
| 크리덴셜 | **샌드박스 밖**에서 주입 | 프로세스 env | 프로세스 env | 프로세스 env | 프로세스 env |
| 스케일 모델 | 수백만 Actor ↔ 소수 Pod 다중화 | 배포처 의존 | LangGraph Platform 의존 | AgentOS (FastAPI) 수평 확장 | Enterprise 플랫폼 의존 |
| 짝이 되는 런타임 | (자기 자신) | **Bedrock AgentCore Runtime** | LangGraph Platform | AgentOS | CrewAI AMP |

**관계를 한 문장으로**: Strands, LangChain, Agno, CrewAI로 *에이전트 프로그램*을 짜고, 그걸 컨테이너 이미지로 빌드해 `ActorTemplate`으로 등록하면 Substrate가 *그 프로그램의 인스턴스 수백만 개*를 격리해서 싸게 돌려준다. 둘을 같이 쓰는 것이 정상적인 사용법이다.

```mermaid
flowchart LR
    subgraph DEV["개발 — 프레임워크"]
        CODE["Strands · LangGraph · Agno · CrewAI 코드<br/>+ HTTP 서버 (port 80, /readyz)"]
    end
    IMG["OCI 이미지"]
    subgraph SUB["실행 — Agent Substrate"]
        TPL["ActorTemplate<br/>image · limits · wakeupProbe · MEMORY"]
        GOLD["Golden Snapshot"]
        ACT["Actor × N<br/>(사용자 · 세션마다)"]
    end
    HAR["하니스<br/>(턴 종료 시 SuspendActor)"]
    CODE --> IMG --> TPL --> GOLD --> ACT
    HAR -->|"Resume · Suspend"| ACT
```

### 10.2 실제 경쟁자 — 에이전트 실행 런타임·샌드박스

| 항목 | **Agent Substrate** | **kubernetes-sigs/agent-sandbox** | **AWS Bedrock AgentCore Runtime** | **E2B** | **Daytona · Modal Sandboxes** |
|---|---|---|---|---|---|
| 형태 | OSS, 자체 K8s에 설치 | OSS K8s CRD (SIG Apps) | 매니지드 서비스 | 매니지드 + 셀프호스트 | 매니지드 위주 |
| 격리 | gVisor · Cloud Hypervisor | gVisor · Kata (RuntimeClass) | microVM (세션별) | Firecracker microVM | 컨테이너 · gVisor 계열 |
| 단위 | Actor ↔ Worker **다중화** | Sandbox = **Pod 1개** | 세션별 microVM | Sandbox = VM 1개 | Sandbox 1개 |
| 메모리 스냅샷 resume | ✅ 핵심 기능, 다른 Pod로 이동 가능 | 제한적 (Pod 수명에 묶임) | 세션 내 유지, 세션 종료 시 소멸 | pause·resume 지원 | 제품별 상이 |
| 크리덴셜 격리 | egress 게이트웨이 주입 | 없음 (직접 구성) | AgentCore Identity (별도 서비스) | 없음 | 없음 |
| 대상 | 플랫폼 팀이 수백만 에이전트를 운영 | K8s에서 에이전트 Pod 수명 관리 | AWS 위 서버리스 에이전트 배포 | 코드 실행 샌드박스 API | 코드 실행·개발환경 |
| 운영 부담 | 높음 (K8s, Postgres, 스토리지) | 중간 | 낮음 | 낮음 (매니지드) | 낮음 |

- **agent-sandbox와의 관계**: Google 문서는 Substrate가 Agent Sandbox의 능력 위에 서되 "워크로드 1개 = Pod 1개" 결합을 끊어 K8s 컨트롤 플레인 병목을 우회한다고 설명한다. 둘은 병행해서 쓸 수 있다.
- **AgentCore Runtime과의 대응**: 개념이 가장 비슷하다. 둘 다 프레임워크에 비종속이고, 세션·에이전트마다 microVM급 격리를 두며, 신원과 egress를 분리한다. 차이는 **Substrate는 여러 Actor를 한 Pod에 다중화하고 메모리 스냅샷으로 Pod 사이를 "텔레포트"한다**는 점, 그리고 **자체 인프라에 OSS로 설치한다**는 점이다.

### 10.3 Google 에이전트 스택 내 위치

| 레이어 | Google 구성 | 대응 OSS·AWS |
|---|---|---|
| 프레임워크 | ADK | Strands · LangGraph · Agno · CrewAI |
| 분산 에이전트 런타임 | **AX** (이벤트 로그, 재개, 감사) — [분석](../../ai-agents/ax/analysis.md) | Temporal 계열 durable execution, AgentCore Runtime 일부 |
| 실행 기반 | **Agent Substrate** | AgentCore Runtime(컴퓨트), E2B |
| 격리 프리미티브 | gVisor · Agent Sandbox | Firecracker · Kata |
| 인프라 | GKE | EKS · ECS |

### 10.4 이 레포에서 분석한 유사·연관 프로젝트

Substrate와 같은 레이어(K8s 위 멀티테넌트 Actor 다중화 + 메모리 스냅샷)를 직접 구현한 프로젝트는 레포에 없다. 아이디어나 일부 메커니즘이 겹치는 것은 아래와 같다.

| 프로젝트 | 겹치는 점 | 다른 점 |
|---|---|---|
| [Open Agents (Vercel)](../../ai-agents/open-agents/README.md) | **가장 비슷한 발상.** 세션마다 Firecracker microVM을 두고, 30분 idle이면 hibernate(snapshot + stop), 요청이 오면 resume | 매니지드 Vercel Sandbox를 *소비하는 앱*이다. 에이전트는 VM **밖**에서 도구 호출로 VM을 조작하는데, Substrate는 에이전트를 샌드박스 **안**에 넣는다. 세션 1개 = VM 1개로 다중화가 없다. 대신 Substrate가 하니스에 맡기는 idle 타이머 기반 suspend 정책(durable lifecycle workflow)을 직접 구현했다 |
| [Google AX](../../ai-agents/ax/analysis.md) | Substrate 위에서 도는 하니스. `CreateActor` → gVisor Actor 복원 → 완료 시 `SuspendActor` | 비슷한 게 아니라 **바로 위 레이어**다. 대화 상태는 이벤트 로그로 보존하고, Substrate 스냅샷은 컴퓨트 재개용으로 쓴다 |
| [Omnigent](../../ai-agents/omnigent/omnigent-analysis.md) | 보안 철학이 같다. 샌드박스 env allowlist로 `AWS_*`·API 키 차단, `egress_relay`, `credential_proxy`, control-plane socket 차단 | 단일 호스트의 **프로세스 레벨** 샌드박스(bwrap·Seatbelt)다. VM 격리, 스냅샷, 다중화가 없다. 원격 실행은 Modal·Daytona·K8s 배포 템플릿에 위임한다 |
| [DeerFlow](../../ai-agents/deer-flow/deer-flow-agent-architecture.md) | `SandboxProvider`(local · AIO Docker · K8s provisioner)가 thread마다 샌드박스를 acquire·release | 컨테이너 레벨이고 스냅샷이 없다. Substrate를 새 `SandboxProvider` 구현으로 꽂을 수 있는 구조다 |
| [Kagent](../../kubernetes/kagent/kagent-analysis.md) | K8s 네이티브 에이전트 | 레포 문서는 Agent CRD → Deployment(에이전트 1개 = Pod 1개) 구조를 다룬다. 이것이 바로 Substrate가 대체하는 모델이며, kagent는 이후 실행 계층으로 Substrate 채택을 발표했다 (레포 문서에는 아직 반영되지 않음) |
| [Hermes Agent](../../ai-agents/hermes-agent/Hermes-Agent_심층분석.md) | 터미널 백엔드로 Modal·Daytona를 써서 idle 비용을 줄인다 | 에이전트 쪽에서 원격 샌드박스를 고르는 방식이다. Nous Research는 Substrate 디자인 파트너다 |
| [Mantis (Google)](../../security/mantis/mantis-analysis.md) | PoC 재현 샌드박스로 gVisor `runsc` 사용 | 격리 기술만 같다 |

---

## 11. 종합 평가

### 11.1 강점

- **문제 정의가 정확하다.** "에이전트는 대부분 idle이고, untrusted이며, 수가 많다"는 세 특성을 동시에 겨냥한 설계는 드물다.
- **앱에 투명한 상태 보존.** 프레임워크 체크포인트가 놓치는 OS 레벨 상태(설치 패키지, 자식 프로세스, 열린 파일)까지 복원한다. 코딩 에이전트처럼 환경 자체가 상태인 워크로드에 특히 강하다.
- **보안이 덧붙이기가 아니라 기본값이다.** 일반 컨테이너는 아예 지원하지 않는다. default-deny 네트워크, 샌드박스 내 크리덴셜 0, Actor별 SPIFFE 신원을 갖췄고, 메모리 스냅샷에 비밀이 남지 않는 구조다.
- **K8s 역할 분담이 현명하다.** 저빈도 인프라는 K8s(CRD, Deployment)에, 고빈도 상태는 Postgres에 맡겨 K8s 생태계를 버리지 않으면서 병목은 피했다.
- **코드 품질이 높다.** 멱등 워크플로, 핫패스 lease 회피, P2C 스케줄러, version skew 정책 등 대규모 운영을 염두에 둔 결정이 코드와 주석에 일관되게 남아 있다.

### 11.2 약점·리스크

- **혼자서는 반쪽이다.** 언제 suspend할지, 세션을 어떻게 라우팅할지, 대화 이력을 어떻게 관리할지는 하니스가 맡는다. AX나 kagent 같은 상위 레이어를 쓰거나 직접 만들어야 한다.
- **운영 복잡도가 높다.** PostgreSQL, object storage, gVisor·nested virt 노드, Envoy, 인증서 체계까지 직접 운영해야 한다. 공식 지원 환경은 GKE 중심이다.
- **장기 연결 비보존.** suspend 경계에서 TCP 연결이 끊기므로 LLM 스트리밍이나 MCP 세션을 쓰는 에이전트는 재연결 로직이 필요하다.
- **GPU 미지원.** 셀프호스트 모델 추론은 별도 계층으로 분리해야 한다.
- **역사가 짧다.** 공개 6개월 만에 1.0이 나왔다. 성능 수치는 대부분 벤더 측정치다.
- **SDK 부재.** gRPC proto와 Go 클라이언트만 있어 Python 중심 팀은 클라이언트를 직접 생성해야 한다.

### 11.3 적합 · 부적합

| 적합 | 부적합 |
|---|---|
| 사용자·세션마다 격리된 에이전트를 **수천~수백만** 개 운영하는 SaaS·플랫폼 | 에이전트 몇 개를 띄우는 사내 자동화 (프레임워크 + 일반 배포로 충분) |
| 코딩 에이전트·셸 실행 등 **untrusted code** 실행 환경 (Claude Code·Codex 멀티테넌트) | GPU가 필요한 로컬 추론 결합형 에이전트 |
| RL 롤아웃·에이전트 벤치마크처럼 **짧고 많은 샌드박스** 대량 생성 | 매니지드 서비스를 선호하고 K8s 운영 역량이 없는 팀 (AgentCore·E2B가 낫다) |
| 이미 K8s 플랫폼 팀이 있고 에이전트 인프라를 내재화하려는 조직 | 장기 TCP 연결이 핵심인 워크로드 |

### 11.4 엔지니어 관점 인사이트

1. **"프레임워크냐 런타임이냐"를 먼저 구분하라.** Strands, LangChain, Agno, CrewAI 중 무엇을 고를지는 *에이전트 로직을 어떻게 짤지*의 문제다. Substrate를 쓸지는 *그 에이전트 1만 개를 어디서 어떻게 격리해서 돌릴지*의 문제다. 두 결정은 서로 독립적이다.
2. **AWS 환경이라면 비교 대상은 AgentCore Runtime이다.** Strands + AgentCore 조합의 OSS·셀프호스트 대안이 "아무 프레임워크 + EKS 위 Substrate"다. 다만 EKS는 공식 설치 경로가 없고, SigV4 크리덴셜 주입이 없으며, gVisor·nested virt 노드를 직접 구성해야 한다는 점을 감안해야 한다.
3. **suspend 친화적인 에이전트 설계가 필요하다.** 턴 단위로 상태를 마무리하고, resume 후 외부 연결을 다시 맺으며, `/readyz`를 빠르게 여는 HTTP 서버로 감싸는 것이 Substrate 위 에이전트의 사실상 표준 형태다.
4. **상태 전략은 이중화하는 게 안전하다.** 프레임워크 레벨 영속화(LangGraph checkpointer, Agno storage)는 *논리 상태의 진실 원천*으로 두고, Substrate 스냅샷은 *환경과 워밍업 비용을 아끼는 캐시*로 쓰는 조합이 장애에 강하다. 비동기 suspend 유실이나 템플릿 교체 시 cold boot 같은 경우에도 논리 상태가 살아남는다.

---

## 참고 자료

- 소스: https://github.com/agent-substrate/substrate — `docs/concepts/architecture.md`, `docs/reference/glossary.md`, `docs/reference/api-guide.md`, `docs/guides/egress-credential-injection.md`, `cmd/ateapi/internal/controlapi/workflow_resume.go`, `cmd/ateapi/internal/scheduling/scheduling.go`, `internal/wakeupprobe/wakeupprobe.go`, `internal/ateworker/suspend/suspend.go`
- [Google Open Source Blog — Sandboxing untrusted AI agents at scale (2026-11)](https://opensource.googleblog.com/2026/11/sandboxing-untrusted-ai-agents-at-scale.html)
- [Google Cloud Blog — Agent Substrate available on GKE (2026-09)](https://cloud.google.com/blog/products/containers-kubernetes/agent-substrate-available-on-gke)
- [GKE Docs — About Agent Substrate](https://docs.cloud.google.com/kubernetes-engine/ai-ml/about-agent-substrate)
- [Google Cloud Blog — Agent Sandbox on GKE and Agent Substrate (2026-05)](https://cloud.google.com/blog/products/containers-kubernetes/bringing-you-agent-sandbox-on-gke-and-agent-substrate)
- [The New Stack — Kubernetes AI agent runtime](https://thenewstack.io/kubernetes-ai-agent-runtime/)
- [Upstash — AI Agent Sandboxes Compared (2026)](https://upstash.com/blog/ai-agent-sandbox-providers-compared-2026)
