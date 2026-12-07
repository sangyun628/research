# Wren AI — 핵심 아이디어와 매커니즘 (2026-12, Open Context Engine)

> **시각화 버전**: [wren-ai-core-mechanisms.html](wren-ai-core-mechanisms.html) — 단계별 쿼리 플래닝 스텝퍼, SQL 양파 다이어그램, 학습 루프 등 인터랙티브 시각화 포함. 이 문서는 그 요약본이다.
> **분석 대상**: [Canner/WrenAI](https://github.com/Canner/WrenAI) @ `9907739` (2026-12-02), `wrenai` 0.18.0
> **이전 버전(v1 GenBI Classic) 분석**: [analysis.md](analysis.md)

---

## 1. 한 줄 정의

비즈니스 의미를 파일(MDL YAML + `knowledge/*.md`)로 고정하고, **외부 에이전트가 모델 이름으로 쓴 SQL을 Rust 엔진이 결정론적으로 펼쳐 실행**하는 시맨틱 엔진 + 컨텍스트 레이어.

| 아이디어 | 내용 |
|---|---|
| **SQL은 LLM이, 의미는 MDL이** | 에이전트는 모델·컬럼 이름만 고른다. 물리 테이블, 조인 조건, 계산식, 행·열 권한, 방언은 엔진이 결정 |
| **정확성 = 프리미티브** | `fetch → recall → dry-plan → query → store`를 에이전트가 직접 조합. 순서는 Markdown Skill이 안내 |
| **LLM은 제품 밖, 컨텍스트는 Git 안** | OSS 코어(`wren query`, `wren ask` 포함)는 LLM을 호출하지 않음. 지식은 리뷰 가능한 파일, 벡터 인덱스는 파생물 |

## 2. 진화 — 채팅 BI 앱 → 에이전트용 컨텍스트 엔진

2026-05-07 `Canner/wren-engine`이 `core/`로 합쳐지고, 기존 Docker 앱(wren-ui · wren-ai-service · wren-launcher)은 `legacy/v1`(태그 `v1-final`)로 동결됐다.

```mermaid
flowchart LR
  subgraph V1["v1 · GenBI Classic — LLM이 제품 안에"]
    direction TB
    UI1["wren-ui<br/>Next.js 채팅"] --> AIS["wren-ai-service<br/>의도 분류 · 검색 · 생성 · 보정"]
    AIS --> LLM1["LLM · LiteLLM"]
    AIS --> QD[("Qdrant")]
    AIS --> ENG1["wren-engine · HTTP"]
  end
  subgraph V2["현재 — LLM은 사용자의 에이전트"]
    direction TB
    AG["에이전트<br/>Claude Code · Cursor · MCP"] -. "Skill이 순서 안내" .-> CLI["wren CLI · SDK · MCP"]
    CLI --> CTX["프로젝트 파일<br/>MDL · knowledge"]
    CLI --> MEM[("LanceDB / grep")]
    CLI --> CORE["wren-core<br/>in-process PyO3"]
  end
  V1 == "2026-05-07 엔진 통합" ==> V2
```

| 축 | v1 Classic | 현재 |
|---|---|---|
| LLM 위치 | 제품 내부 (LiteLLM) | 외부 에이전트 |
| 보정 루프 | 내부 자동 보정 최대 3회 | 에이전트가 구조화 에러(유효 필드 목록, 정책 코드, hint)를 보고 수정 |
| 검색 | Qdrant (Haystack + Hamilton) | LanceDB(옵션) 또는 grep |
| 엔진 | 별도 HTTP 서비스 | PyO3 in-process, 브라우저는 wasm |
| 배포 | docker compose | `pip install wrenai` + `npx skills add Canner/WrenAI` |
| 라이선스 | AGPL-3.0 | core·sdk·skills Apache-2.0, docs CC BY 4.0 |

## 3. 컨텍스트 5겹

| 겹 | 질문 | Wren의 위치 | 상태 |
|---|---|---|---|
| Structural | 어떤 데이터가 있나 | MDL models · relationships | 출시 |
| Semantic | 무엇을 뜻하나 | 계산 필드 · views · cubes | 출시 |
| Business | 이 회사에선 무슨 뜻인가 | MDL + `knowledge/rules` | 출시 |
| Operational | 어떻게 안전하게 쓰나 | strict · read-only · RLAC/CLAC · declared defaults | 개발 중 |
| Behavioral | 무엇이 통했나 | `knowledge/sql/*.md` + memory recall | 개발 중 |

## 4. 아키텍처

```mermaid
flowchart TB
  subgraph L1["① Agent workflow"]
    AGT["에이전트 · LLM"] --> SK["Skills"]
  end
  subgraph L2["② Project context"]
    MDL["MDL YAML"]
    KN["knowledge/ rules · sql"]
    MEM[("memory index")]
  end
  subgraph L3["③ Planning engine"]
    POL["정책 검사"] --> CTE["CTERewriter · sqlglot"]
    CTE <-->|"모델별 transform_sql"| CORE["wren-core · Rust"]
  end
  subgraph L4["④ Execution"]
    CONN["Connectors"] --> DS[("Data source")]
  end
  SK --> CLI["wren CLI · MCP · SDK"]
  CLI --> L2
  KN -- "index" --> MEM
  MDL -- "context build" --> POL
  CTE -- "계획된 SQL" --> CONN
```

## 5. 쿼리 플래닝 — 실제 dry-plan 추적

v5-jaffle 예제에 `orders.customer_name = customer.name`(MANY_TO_ONE 계산 필드)을 추가하고 `wren dry-plan -d postgres` 실행.

| 단계 | 담당 | 하는 일 |
|---|---|---|
| 0 | 에이전트 | `SELECT customer_name, SUM(amount) AS revenue FROM orders GROUP BY 1 ORDER BY 2 DESC LIMIT 5` |
| 1 | `policy.py` | sqlglot 파싱 + 1차 정책: read-only(항상), strict mode, denied functions |
| 2 | `ManifestExtractor` | `extract_by(["orders"])` → 관계로 닿는 모델만 담은 부분 매니페스트. SessionContext는 LRU 32 캐시 |
| 3 | `CTERewriter` | qualify 후 모델별 사용 컬럼 수집 `{orders: [customer_name, amount]}` |
| 4 | wren-core | `SELECT "orders"."customer_name", "orders"."amount" FROM "orders"` → customers와 RIGHT OUTER JOIN, orders 원천은 `ref_sql`로 |
| 5 | `CTERewriter` | 바깥 별칭을 `wren_src_orders`로 바꾸고 `WITH orders AS (…)`로 주입 — **사용자 SQL 본문은 그대로** |
| 6 | `policy.py` · sqlglot | 계획된 SQL 재검사(뷰·ref_sql 인라인이 쓰기문을 들여오는지) + postgres 렌더 |
| 7 | Connector | `query(sql, limit)` → PyArrow / `dry_run(sql)` |

실제 출력(정리):

```sql
WITH orders AS (
  SELECT "wren_src_orders".customer_name AS customer_name, "wren_src_orders".amount AS amount
  FROM (
    SELECT __relation__1.amount AS amount, __relation__1."name" AS customer_name
    FROM (
      SELECT customers."id", customers."name", orders.amount, orders.customer_id
      FROM (… SELECT __source."id", __source."name" FROM "public".customers AS __source …) AS customers
      RIGHT OUTER JOIN (
        SELECT __source.amount, __source.customer_id
        FROM (SELECT id, customer_id, amount FROM public.raw_orders) AS __source
      ) AS orders ON customers."id" = orders.customer_id
    ) AS __relation__1
  ) AS "wren_src_orders"
)
SELECT customer_name, SUM(amount) AS revenue FROM orders GROUP BY 1 ORDER BY 2 DESC LIMIT 5
```

**이름 그림자(name shadowing) CTE**: 모델과 같은 이름의 CTE를 앞에 붙여 원래의 `FROM orders`가 확장된 모델에 바인딩되게 한다 → 원문 보존(리뷰·디버깅), 의미론(wren-core)과 방언(sqlglot)의 분리, 모델별 최소 컬럼 전개.

## 6. wren-core 내부 (Rust · DataFusion v55)

wren-core는 쿼리를 실행하지 않는다(Unparse 모드). 모델을 `scan()`이 `unreachable!`인 테이블로 등록하고, 논리 계획을 Wren 규칙으로 다시 쓴 뒤 SQL로 역파싱한다.

```mermaid
flowchart TB
  IN["모델 단위 SQL"]
  subgraph S1["① 컨텍스트 준비"]
    direction LR
    REG["AnalyzedWrenMDL<br/>Lineage · 큐브 검증"] --> TBL["WrenDataSource 등록<br/>CLAC 컬럼 제외"] --> LP["create_logical_plan"]
  end
  subgraph S2["② 분석 규칙 — 등록 순서"]
    direction LR
    R1["ExpandWrenViewRule"] --> R2["ModelAnalyzeRule<br/>TableScan → ModelPlanNode"] --> R3["ModelGenerationRule<br/>__source · __relation__N · GROUP BY PK"] --> R4["TimestampSimplify<br/>WrenTypeCoercion"]
  end
  subgraph S3["③ 최적화 · 역파싱"]
    direction LR
    OPT["제한된 옵티마이저"] --> UNP["Unparser + WrenDialect"] --> OUT["확장된 SQL"]
  end
  IN --> S1
  S1 --> S2
  S2 --> S3
```

| 계산 필드 유형 | 예 | 생성 SQL 모양 |
|---|---|---|
| 일반 컬럼 | `amount` | `__source`에서 필요한 컬럼만 투영 |
| to-one 경로식 | `customer.name` | 관련 모델과 RIGHT OUTER JOIN → `__relation__1` |
| to-many 집계 | `SUM(orders.amount)` (기준 customers) | 관계 조인 후 **기준 모델 PK로 GROUP BY** 서브쿼리 → PK로 재조인(팬아웃 방지, PK 필수) |

- **Lineage 프루닝**: `required_fields_map`, `required_dataset_topo`(petgraph, 순환 거부)로 쓰지 않은 관계는 조인하지 않는다.
- **RLAC**: `@prop`을 리터럴로만 치환해 모델 투영 위 `Filter`로 주입. **CLAC**: 조건 불충족 컬럼은 테이블 스키마에서 제거.
- **제약**: 상관 서브쿼리 미지원(TPC-H Q2·Q4·Q15·Q17·Q20·Q21·Q22), pushdown 비활성으로 출력이 깊게 중첩.

## 7. 메모리 & 학습 루프

| 컬렉션 | 원천 | 행 단위 | 임베딩 |
|---|---|---|---|
| `schema_items` | MDL + `knowledge/rules/` | model·column·relationship·view·cube·measure… 요소당 1행 | 합성 문장 |
| `query_history` | `knowledge/sql/*.md` + seed | NL→SQL 쌍당 1행 | NL만 |

- 기본 임베딩 `paraphrase-multilingual-MiniLM-L12-v2` (384d, max_seq 128).
- **"Hybrid retrieval"의 실체는 크기 스위치**: 평문 스키마가 30,000자 이하면 전문 반환, 크면 순수 벡터 top-k. BM25·RRF·리랭커 없음.
- grep 백엔드(기본): 토큰 교집합 점수 + 질문 전체 부분문자열 일치 시 +5. `fetch` 불가.
- `store` → `knowledge/sql/<slug>.md`(frontmatter `nl`, `sql`, `source`, `tags`…). **학습 = 리뷰 가능한 few-shot의 누적**.

```mermaid
sequenceDiagram
  autonumber
  participant A as 에이전트 LLM
  participant W as wren CLI
  participant M as Memory
  participant E as wren-core
  participant D as DB
  A->>W: wren memory fetch -q "..."
  W->>M: get_context
  M-->>A: 관련 모델 · 컬럼 · 규칙
  A->>W: wren memory recall -q "..."
  M-->>A: 유사 NL-SQL 예시
  A->>W: wren dry-plan --sql "..."
  W->>E: 모델별 transform_sql
  E-->>A: 확장된 SQL 또는 구조화 에러
  A->>W: wren --sql "..."
  W->>D: 커넥터로 실행
  D-->>A: Arrow 결과
  A->>W: wren memory store --nl --sql
```

## 8. Skills — 점진적 공개 + 버전 고정

- `npx skills add Canner/WrenAI`는 ~50줄 발견용 스텁만 설치. 실제 가이드는 `wren skills get <name>`이 **설치된 휠 내부**(`skills_content/`)에서 출력 → 문서·CLI 버전 드리프트 없음.
- 스킬: `onboarding`, `generate-mdl`, `usage`, `enrich-context`, `dlt-connector`, `genbi`, `wren-planner`.
- `wren ask --guided|--direct`: LLM 호출 없이 프롬프트 템플릿만 채움(약한 모델엔 엄격한 절차, 강한 모델엔 최소 래핑).
- enrich-context grill(한 번에 한 질문) / auto-pilot(`raw/` 문서 자동 반영, 충돌 시 grill로 승격) — 프롬프트 수준 지시.

## 9. 거버넌스 게이트 (실제 에러 출력)

| # | 게이트 | 시점 | 예 |
|---|---|---|---|
| 1 | Read-only (항상) | pre-plan | `[BLOCKED_STATEMENT] 'DELETE' is not a read-only query.` |
| 2 | Strict mode | pre-plan | `[MODEL_NOT_FOUND] Table 'raw_orders' is not defined in the MDL manifest.` |
| 3 | Denied functions | pre-plan | `[BLOCKED_FUNCTION] Function 'pg_sleep' is not allowed.` |
| 4 | MDL 계획 | plan | `No field named orders.total_price … Valid fields are orders.id, …` |
| 5 | 계획 후 재검사 | post-plan | 인라인된 뷰·ref_sql의 쓰기문 차단 |
| 6 | Declared defaults | governed 호스트 | 규칙 누락 시 실행 거부 + rule id + 재작성 hint |
| 7 | 실행 제한 | execution | read_only: 재귀 CTE·한정 테이블 금지, governed: 100행×20열 |

- **Declared defaults**(`exclude_rows`, `require_rate_join`, `sale_statuses`)는 필터를 주입하지 않고 **누락을 증명해 거부**한다.
- **관찰된 사각지대**: 단일 테이블 쿼리의 비한정 미존재 컬럼(`SELECT total_price FROM orders`)은 strict mode에서도 dry-plan을 통과하고 DB 실행 단계에서야 실패한다(`o.total_price`로 한정하면 계획 단계에서 실패). (wrenai 0.18.0, `-d postgres`)

## 10. GenBI 앱

`wren genbi build`는 앱을 만들지 않고 에이전트용 빌드 지시문을 출력 → 에이전트가 `apps/<name>/index.html` 작성 → 브라우저에서 `wren-core-wasm`(DataFusion LocalRuntime, 방언 unparse 없음)으로 parquet/duckdb 스냅샷 쿼리 → `verify`(구조·시크릿 스캔) → Vercel/Cloudflare Pages 배포.

## 11. 경쟁·비교

| 제품 | LLM 위치 | 의미 정의 | SQL 처리 | 이식성 |
|---|---|---|---|---|
| **Wren AI (현재)** | 외부 에이전트 | MDL + rules/sql Markdown | 에이전트 SQL → 엔진 전개 | 22+ 소스, Git, OSS |
| Wren Classic (v1) | 제품 내부 | UI 모델링 MDL | 내부 RAG → 생성 → 보정 | 동결 |
| Cube | 외부(MCP) + 자사 에이전트 | Cube 데이터 모델 | measure/dimension API, 사전 집계 | 다중 웨어하우스 |
| dbt Semantic Layer | 외부(dbt MCP) | dbt YAML 메트릭 | MetricFlow가 SQL 생성 | dbt 생태계 |
| Snowflake Cortex Analyst | 플랫폼 내부 | Semantic View/YAML | 플랫폼 생성·실행 | Snowflake 전용 |
| Databricks Genie | 플랫폼 내부 | UC Metric View | 플랫폼 생성·실행 | Databricks 전용 |
| Vanna | 라이브러리 내부 | DDL·문서·SQL 예시 | LLM raw SQL 직접 실행 | OSS (의미 엔진 없음) |

## 12. 종합 평가

**강점**: LLM 판단 영역의 구조적 축소 · 사용자 SQL 무손상 CTE 리라이팅 · Markdown이 진실/인덱스는 파생 · 에이전트 불가지론 · Python/브라우저 동일 엔진.

**약점·리스크**: 일반 CLI 경로의 워크플로 준수는 강제가 아닌 권고 · 검색이 순수 벡터(BM25·리랭커 없음) · 상관 서브쿼리 미지원과 깊은 중첩 SQL · 2026-05 대개편 이후 빠른 API 변화 · 사용자/그룹 기반 보안·GenBI UI·Agentic Mode는 상용.

**재사용 가능한 패턴**

1. LLM이 결정할 표면을 줄이고 나머지는 결정론적 컴파일러로.
2. 이름 그림자 CTE로 원문 보존 + 의미 주입.
3. 정책은 계획 전·후 두 번.
4. Skill은 도구(CLI)가 직접 서빙해 버전 드리프트 제거.
5. 학습은 파인튜닝이 아니라 리뷰 가능한 few-shot 파일의 누적.
6. 규칙은 몰래 "주입"하지 말고 "누락 시 거부 + 힌트".

## 출처

- 소스: [Canner/WrenAI](https://github.com/Canner/WrenAI) `core/`, `skills/`, `examples/v5-jaffle`, `docs/core/`
- 실행 검증: `wrenai==0.18.0` 설치 후 `wren context build` / `dry-plan` / `cube query --sql-only` (2026-12-06)
- [GenBI for AI agents — open context layer (2026-06-22)](https://getwren.ai/post/genbi-for-ai-agents-open-context-layer)
- [The missing context layer for AI agents over business data (2026-04-02)](https://getwren.ai/post/the-missing-context-layer-for-ai-agents-over-business-data)
- [dbt — Semantic layer vs text-to-SQL (2026)](https://docs.getdbt.com/blog/semantic-layer-vs-text-to-sql-2026) · [Cube — Semantic layer for AI agents 2026](https://cube.dev/articles/semantic-layer-for-ai-agents-2026) · [Atlan — Cortex Analyst vs text-to-SQL](https://atlan.com/know/snowflake/cortex-analyst-vs-text-to-sql/)
