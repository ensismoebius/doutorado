-- thesis_review minimal schema (Cycle 3)
-- Created by Plug (a26@el-micrito) on 2026-12-21
-- No thesis content indexed. Minimal structure for traceability/memory.
-- NOTE: append-only enforcement for audit_logs/approvals should be added via triggers/policy in a later authorized cycle.

SET NAMES utf8mb4;
SET time_zone = '+00:00';

CREATE TABLE IF NOT EXISTS agents (
  id CHAR(36) PRIMARY KEY,
  name VARCHAR(64) NOT NULL UNIQUE,
  role VARCHAR(64) NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS cycles (
  id CHAR(36) PRIMARY KEY,
  cycle_no INT NOT NULL UNIQUE,
  name VARCHAR(255) NOT NULL,
  status VARCHAR(32) NOT NULL,
  objective TEXT,
  started_at TIMESTAMP NULL,
  ended_at TIMESTAMP NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS documents (
  id CHAR(36) PRIMARY KEY,
  path TEXT NOT NULL,
  doc_type VARCHAR(32) NOT NULL,
  title TEXT,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  metadata JSON NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS chapters (
  id CHAR(36) PRIMARY KEY,
  document_id CHAR(36) NOT NULL,
  chapter_no INT NULL,
  title TEXT,
  source_path TEXT,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_chapters_document FOREIGN KEY (document_id) REFERENCES documents(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS sections (
  id CHAR(36) PRIMARY KEY,
  chapter_id CHAR(36) NOT NULL,
  parent_section_id CHAR(36) NULL,
  section_no VARCHAR(32) NULL,
  title TEXT,
  source_path TEXT,
  line_start INT NULL,
  line_end INT NULL,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_sections_chapter FOREIGN KEY (chapter_id) REFERENCES chapters(id),
  CONSTRAINT fk_sections_parent FOREIGN KEY (parent_section_id) REFERENCES sections(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS paragraphs (
  id CHAR(36) PRIMARY KEY,
  section_id CHAR(36) NULL,
  chapter_id CHAR(36) NULL,
  paragraph_no INT NULL,
  source_path TEXT,
  line_start INT NULL,
  line_end INT NULL,
  latex_raw MEDIUMTEXT,
  text_normalized MEDIUMTEXT,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  metadata JSON NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_paragraphs_section FOREIGN KEY (section_id) REFERENCES sections(id),
  CONSTRAINT fk_paragraphs_chapter FOREIGN KEY (chapter_id) REFERENCES chapters(id),
  FULLTEXT KEY ft_paragraphs_text (text_normalized)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS sentences (
  id CHAR(36) PRIMARY KEY,
  paragraph_id CHAR(36) NOT NULL,
  sentence_no INT NULL,
  text_normalized TEXT,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_sentences_paragraph FOREIGN KEY (paragraph_id) REFERENCES paragraphs(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS equations (
  id CHAR(36) PRIMARY KEY,
  section_id CHAR(36) NULL,
  paragraph_id CHAR(36) NULL,
  equation_no VARCHAR(64) NULL,
  latex_raw TEXT,
  source_path TEXT,
  line_start INT NULL,
  line_end INT NULL,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_equations_section FOREIGN KEY (section_id) REFERENCES sections(id),
  CONSTRAINT fk_equations_paragraph FOREIGN KEY (paragraph_id) REFERENCES paragraphs(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS figures (
  id CHAR(36) PRIMARY KEY,
  section_id CHAR(36) NULL,
  label VARCHAR(255) NULL,
  caption_text MEDIUMTEXT,
  source_path TEXT,
  line_start INT NULL,
  line_end INT NULL,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_figures_section FOREIGN KEY (section_id) REFERENCES sections(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS tables_src (
  id CHAR(36) PRIMARY KEY,
  section_id CHAR(36) NULL,
  label VARCHAR(255) NULL,
  caption_text MEDIUMTEXT,
  source_path TEXT,
  line_start INT NULL,
  line_end INT NULL,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_tables_section FOREIGN KEY (section_id) REFERENCES sections(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS references_bib (
  id CHAR(36) PRIMARY KEY,
  bib_key VARCHAR(255) NOT NULL UNIQUE,
  entry_type VARCHAR(64) NULL,
  title TEXT,
  year VARCHAR(16) NULL,
  doi VARCHAR(255) NULL,
  url TEXT,
  bib_raw MEDIUMTEXT,
  content_hash CHAR(64),
  version INT NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS citations (
  id CHAR(36) PRIMARY KEY,
  reference_id CHAR(36) NULL,
  paragraph_id CHAR(36) NULL,
  section_id CHAR(36) NULL,
  cite_key VARCHAR(255) NULL,
  source_path TEXT,
  line_no INT NULL,
  context_text TEXT,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_citations_reference FOREIGN KEY (reference_id) REFERENCES references_bib(id),
  CONSTRAINT fk_citations_paragraph FOREIGN KEY (paragraph_id) REFERENCES paragraphs(id),
  CONSTRAINT fk_citations_section FOREIGN KEY (section_id) REFERENCES sections(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS tasks (
  id CHAR(36) PRIMARY KEY,
  cycle_id CHAR(36) NULL,
  assigned_agent_id CHAR(36) NULL,
  title VARCHAR(255) NOT NULL,
  status VARCHAR(32) NOT NULL,
  priority VARCHAR(16) NULL,
  description TEXT,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_tasks_cycle FOREIGN KEY (cycle_id) REFERENCES cycles(id),
  CONSTRAINT fk_tasks_agent FOREIGN KEY (assigned_agent_id) REFERENCES agents(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS issues (
  id CHAR(36) PRIMARY KEY,
  cycle_id CHAR(36) NULL,
  agent_id CHAR(36) NULL,
  dimension VARCHAR(32) NOT NULL,
  severity VARCHAR(16) NOT NULL,
  confidence VARCHAR(16) NOT NULL,
  status VARCHAR(32) NOT NULL,
  source_path TEXT,
  location_ref TEXT,
  element_type VARCHAR(32) NULL,
  element_id CHAR(36) NULL,
  title VARCHAR(255) NOT NULL,
  diagnosis TEXT,
  evidence TEXT,
  recommendation TEXT,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_issues_cycle FOREIGN KEY (cycle_id) REFERENCES cycles(id),
  CONSTRAINT fk_issues_agent FOREIGN KEY (agent_id) REFERENCES agents(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS decisions (
  id CHAR(36) PRIMARY KEY,
  issue_id CHAR(36) NULL,
  cycle_id CHAR(36) NULL,
  decided_by VARCHAR(64) NOT NULL,
  decision_type VARCHAR(32) NOT NULL,
  rationale TEXT,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_decisions_issue FOREIGN KEY (issue_id) REFERENCES issues(id),
  CONSTRAINT fk_decisions_cycle FOREIGN KEY (cycle_id) REFERENCES cycles(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS approvals (
  id CHAR(36) PRIMARY KEY,
  cycle_id CHAR(36) NULL,
  issue_id CHAR(36) NULL,
  approver VARCHAR(64) NOT NULL,
  status VARCHAR(32) NOT NULL,
  note TEXT,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_approvals_cycle FOREIGN KEY (cycle_id) REFERENCES cycles(id),
  CONSTRAINT fk_approvals_issue FOREIGN KEY (issue_id) REFERENCES issues(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS evidence (
  id CHAR(36) PRIMARY KEY,
  issue_id CHAR(36) NULL,
  agent_id CHAR(36) NULL,
  evidence_type VARCHAR(64) NOT NULL,
  source_ref TEXT,
  content MEDIUMTEXT,
  content_hash CHAR(64),
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_evidence_issue FOREIGN KEY (issue_id) REFERENCES issues(id),
  CONSTRAINT fk_evidence_agent FOREIGN KEY (agent_id) REFERENCES agents(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS comments (
  id CHAR(36) PRIMARY KEY,
  issue_id CHAR(36) NULL,
  agent_id CHAR(36) NULL,
  target_type VARCHAR(32) NULL,
  target_id CHAR(36) NULL,
  body MEDIUMTEXT NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_comments_issue FOREIGN KEY (issue_id) REFERENCES issues(id),
  CONSTRAINT fk_comments_agent FOREIGN KEY (agent_id) REFERENCES agents(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS revisions (
  id CHAR(36) PRIMARY KEY,
  issue_id CHAR(36) NULL,
  agent_id CHAR(36) NULL,
  target_type VARCHAR(32) NULL,
  target_id CHAR(36) NULL,
  before_hash CHAR(64),
  after_hash CHAR(64),
  patch_text MEDIUMTEXT,
  status VARCHAR(32) NOT NULL DEFAULT 'proposed',
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_revisions_issue FOREIGN KEY (issue_id) REFERENCES issues(id),
  CONSTRAINT fk_revisions_agent FOREIGN KEY (agent_id) REFERENCES agents(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS experiments (
  id CHAR(36) PRIMARY KEY,
  name VARCHAR(255) NOT NULL,
  source_path TEXT,
  description TEXT,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS results (
  id CHAR(36) PRIMARY KEY,
  experiment_id CHAR(36) NULL,
  metric_name VARCHAR(128) NOT NULL,
  metric_value TEXT,
  source_path TEXT,
  evidence_id CHAR(36) NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_results_experiment FOREIGN KEY (experiment_id) REFERENCES experiments(id),
  CONSTRAINT fk_results_evidence FOREIGN KEY (evidence_id) REFERENCES evidence(id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS embeddings (
  id CHAR(36) PRIMARY KEY,
  element_type VARCHAR(32) NOT NULL,
  element_id CHAR(36) NOT NULL,
  model_name VARCHAR(255) NOT NULL,
  model_version VARCHAR(128) NULL,
  dims INT NOT NULL,
  embedding_blob BLOB NULL,
  content_hash CHAR(64),
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_embeddings_element_model (element_type, element_id, model_name, model_version)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS audit_logs (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
  agent_id CHAR(36) NULL,
  cycle_id CHAR(36) NULL,
  action VARCHAR(64) NOT NULL,
  entity_type VARCHAR(64) NULL,
  entity_id CHAR(36) NULL,
  detail JSON NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_audit_agent FOREIGN KEY (agent_id) REFERENCES agents(id),
  CONSTRAINT fk_audit_cycle FOREIGN KEY (cycle_id) REFERENCES cycles(id)
) ENGINE=InnoDB;
