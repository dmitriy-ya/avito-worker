DROP VIEW announcements;

CREATE VIEW announcements AS
SELECT
    i.id,
    i.owner_id,
    COALESCE(d.title, json_extract(latest.data, '$.title')) AS title,
    COALESCE(json_extract(original.data, '$.main'), json_extract(original.data, '$.description'))
        AS original_text,
    COALESCE(d.description, json_extract(latest.data, '$.description')) AS final_text,
    json_extract(i.facts, '$.category.value') AS category,
    json_extract(i.facts, '$.brand.value') AS brand,
    json_extract(i.facts, '$.color.value') AS color,
    json_extract(i.facts, '$.size.value') AS size,
    json_extract(i.facts, '$.condition.value') AS condition,
    i.facts AS characteristics,
    (SELECT ep.recommended_kopecks FROM price_estimates AS ep
     JOIN stage_runs AS sr ON sr.id = ep.run_id
     WHERE ep.item_id = i.id AND sr.invalidated = 0 AND sr.status = 'succeeded'
     ORDER BY sr.finished_at DESC LIMIT 1) AS recommended_price_kopecks,
    CASE WHEN d.price_kopecks IS NOT NULL
         THEN printf('%d.%02d', d.price_kopecks / 100, d.price_kopecks % 100)
         ELSE json_extract(latest.data, '$.price') END AS user_price,
    p.asking_price_kopecks AS published_price_kopecks,
    NULL AS sold_price_kopecks,
    i.purchase_kopecks,
    i.status,
    CASE
        WHEN i.status = 'collecting' THEN 'draft'
        WHEN i.status = 'processing' AND EXISTS (
            SELECT 1 FROM stage_runs AS sr WHERE sr.item_id = i.id
            AND sr.stage = 'photos' AND sr.status = 'succeeded' AND sr.invalidated = 0
        ) THEN 'photo_analysis'
        WHEN i.status = 'processing' THEN 'photo_processing'
        WHEN i.status = 'needs_input' THEN 'clarification'
        WHEN i.status = 'preliminary' THEN CASE
            WHEN json_extract(latest.data, '$.detail_step') = 'price' AND EXISTS (
                SELECT 1 FROM stage_runs AS sr WHERE sr.item_id = i.id
                AND sr.stage IN ('comparables', 'pricing', 'styled_copy')
                AND sr.status = 'running' AND sr.invalidated = 0
            ) THEN 'text_and_pricing'
            WHEN json_extract(latest.data, '$.detail_step') = 'price' THEN 'price_confirmation'
            WHEN json_extract(latest.data, '$.price') IS NOT NULL THEN 'ready'
            ELSE 'clarification'
        END
        ELSE i.status
    END AS lifecycle_phase,
    COALESCE(
        (SELECT sr.implementation_version FROM stage_runs AS sr
         WHERE sr.item_id = i.id AND sr.stage IN ('description', 'styled_copy')
           AND sr.status = 'succeeded' AND sr.invalidated = 0
         ORDER BY sr.finished_at DESC LIMIT 1),
        (SELECT sr.implementation_version FROM stage_runs AS sr
         WHERE sr.item_id = i.id AND sr.stage = 'recognition' AND sr.status = 'succeeded'
         ORDER BY sr.finished_at DESC LIMIT 1)
    ) AS prompt_version,
    i.created_at,
    i.updated_at,
    q.consent_at AS queued_at,
    p.published_at,
    NULL AS sold_at
FROM items AS i
LEFT JOIN preliminary_drafts AS original
    ON original.item_id = i.id AND original.item_revision =
        (SELECT MIN(item_revision) FROM preliminary_drafts WHERE item_id = i.id)
LEFT JOIN preliminary_drafts AS latest
    ON latest.item_id = i.id AND latest.item_revision =
        (SELECT MAX(item_revision) FROM preliminary_drafts WHERE item_id = i.id)
LEFT JOIN queue_entries AS q ON q.item_id = i.id AND q.id =
    (SELECT id FROM queue_entries WHERE item_id = i.id ORDER BY consent_at DESC, id DESC LIMIT 1)
LEFT JOIN drafts AS d ON d.item_id = i.id AND d.version = q.draft_version
    AND i.status IN ('queued', 'published')
LEFT JOIN publications AS p ON p.item_id = i.id
WHERE NOT EXISTS (SELECT 1 FROM photo_batches AS batch WHERE batch.item_id = i.id);

CREATE VIEW announcement_photos AS
SELECT p.*,
    CASE
        WHEN p.processed_path IS NOT NULL THEN 'processed'
        WHEN EXISTS (
            SELECT 1 FROM stage_runs AS sr WHERE sr.item_id = p.item_id
            AND sr.stage = 'photos' AND sr.status = 'running' AND sr.invalidated = 0
        ) THEN 'processing'
        WHEN EXISTS (
            SELECT 1 FROM stage_runs AS sr WHERE sr.item_id = p.item_id
            AND sr.stage = 'photos' AND sr.status = 'failed' AND sr.invalidated = 0
        ) THEN 'failed'
        ELSE 'pending'
    END AS processing_status
FROM photos AS p;
