from knowledge_base.service import (
    DOC_DIR as DOC_DIR,
    artifact_to_document as artifact_to_document,
    build_vector_db_from_files as build_vector_db_from_files,
    ensure_doc_dir as ensure_doc_dir,
    get_all_txt_files as get_all_txt_files,
    main as main,
    rebuild_vector_db as rebuild_vector_db,
)

if __name__ == "__main__":
    main()
