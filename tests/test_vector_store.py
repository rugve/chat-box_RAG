def test_search_finds_right_document_and_page(two_docs):
    hit = two_docs.search("how long should sourdough dough rest before baking?", k=3)[0]
    assert hit.chunk.doc_name == "bread.pdf" and hit.chunk.page == 2

    hit = two_docs.search("Voyager probe interstellar space", k=3)[0]
    assert hit.chunk.doc_name == "space.pdf" and hit.chunk.page == 1


def test_multiple_documents_are_all_searchable(two_docs):
    names = {h.chunk.doc_name for h in two_docs.search("bread starter flour Voyager probe", k=5)}
    assert names == {"bread.pdf", "space.pdf"}
    stats = two_docs.stats()
    assert stats["documents"] == 2 and stats["pages"] == 3 and stats["chunks"] >= 3


def test_unrelated_question_scores_below_floor(two_docs):
    assert two_docs.search("capital city of Australia", k=5, min_score=0.1) == []


def test_empty_store_and_blank_query_return_nothing(store, pdf_bytes):
    assert store.search("anything") == []  # nothing indexed yet

def test_blank_query_returns_nothing(two_docs):
    assert two_docs.search("   ") == []


def test_remove_document(two_docs):
    two_docs.remove_document("bread.pdf")
    assert two_docs.document_names == ["space.pdf"]
    assert all(h.chunk.doc_name == "space.pdf" for h in two_docs.search("sourdough bread flour", k=5))


def test_same_name_replaces_old_document(store, pdf_bytes):
    import pdf_processor

    store.add_document(pdf_processor.process_pdf("a.pdf", pdf_bytes(["Alpha topic about zebras. " * 10])))
    store.add_document(pdf_processor.process_pdf("a.pdf", pdf_bytes(["Beta topic about giraffes. " * 10])))
    assert store.stats()["documents"] == 1
    assert store.search("zebras", k=1, min_score=0.1) == []
    assert store.search("giraffes", k=1, min_score=0.1)


def test_clear(two_docs):
    two_docs.clear()
    assert two_docs.stats() == {"documents": 0, "chunks": 0, "pages": 0}
    assert two_docs.search("bread") == []
