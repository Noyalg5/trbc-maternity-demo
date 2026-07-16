<?php
/**
 * predict_client.php
 *
 * This proves the Python <-> PHP bridge described in PROJECT.md: TRBC's
 * existing platform is PHP/MySQL, and the KTP's new capability (deep
 * learning + explainability) lives in a separate Python FastAPI
 * microservice. This script simulates TRBC's legacy platform calling out to
 * that service — it builds a clinical record the way TRBC's existing PHP
 * app already would (from whatever it reads out of its own MySQL), POSTs it
 * to the Python service's /predict endpoint over plain HTTP with cURL, and
 * renders the returned probabilities + SHAP explanations as an HTML
 * fragment ready to drop into an existing page.
 *
 * In production, this call doesn't live in a standalone script like this
 * one — it sits inside TRBC's existing PHP application, wherever a
 * clinician currently views a patient's clinical summary. Nothing else
 * about that PHP app needs to change: the integration surface is exactly
 * one HTTP call in, one JSON response out.
 *
 * Usage: php predict_client.php
 * (requires the FastAPI service running — `make serve`)
 */

declare(strict_types=1);

// Where the FastAPI service is running (config.yaml's service.host/port,
// default 0.0.0.0:8000). Overridable via env var for other environments.
$serviceUrl = getenv('TRBC_SERVICE_URL') ?: 'http://localhost:8000/predict';

/**
 * A clinical record, in the shape TRBC's existing patient system would
 * already have assembled from its own MySQL `deliveries` table.
 */
$clinicalRecord = [
    'maternal_age' => 32,
    'bmi' => 27.5,
    'parity' => 1,
    'gestational_age_weeks' => 39,
    'systolic_bp' => 118,
    'diastolic_bp' => 76,
    'prior_csection' => false,
    'gestational_diabetes' => false,
    'hypertension' => false,
    'ethnicity' => 'White British',
    'deprivation_decile' => 5,
    'booking_delay_weeks' => 2.0,
];

/**
 * Calls the Python prediction service's /predict endpoint over cURL and
 * returns the decoded JSON response.
 *
 * @throws RuntimeException on a transport error or a non-200 response.
 */
function callPredictService(string $url, array $clinicalRecord): array
{
    $ch = curl_init($url);
    curl_setopt_array($ch, [
        CURLOPT_POST => true,
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_HTTPHEADER => ['Content-Type: application/json'],
        CURLOPT_POSTFIELDS => json_encode($clinicalRecord, JSON_THROW_ON_ERROR),
        CURLOPT_TIMEOUT => 10,
    ]);

    $responseBody = curl_exec($ch);

    if ($responseBody === false) {
        // curl_close() is a no-op as of PHP 8.0 (handles are garbage
        // collected) and deprecated as of 8.5 — intentionally omitted.
        throw new RuntimeException('Could not reach prediction service: ' . curl_error($ch));
    }

    $statusCode = curl_getinfo($ch, CURLINFO_HTTP_CODE);

    if ($statusCode !== 200) {
        throw new RuntimeException("Prediction service returned HTTP {$statusCode}: {$responseBody}");
    }

    return json_decode($responseBody, true, 512, JSON_THROW_ON_ERROR);
}

/**
 * Renders a /predict response as an HTML fragment: the predicted outcome,
 * a probability table for all four outcomes, and the top-3 SHAP drivers —
 * the same three things a clinician would see in the real TRBC UI.
 */
function renderPredictionHtml(array $prediction): string
{
    $outcome = htmlspecialchars(str_replace('_', ' ', $prediction['outcome']));
    $confidencePct = round($prediction['confidence'] * 100, 1);
    $modelVersion = htmlspecialchars($prediction['model_version']);

    $probabilityRows = '';
    foreach ($prediction['probabilities'] as $label => $probability) {
        $probabilityRows .= sprintf(
            "<tr><td>%s</td><td>%s%%</td></tr>\n",
            htmlspecialchars(str_replace('_', ' ', (string) $label)),
            round($probability * 100, 1)
        );
    }

    $explanationItems = '';
    foreach ($prediction['explanations'] as $driver) {
        $explanationItems .= sprintf(
            "<li><strong>%s</strong> &mdash; %s (SHAP value %.3f)</li>\n",
            htmlspecialchars($driver['feature']),
            htmlspecialchars($driver['direction']),
            $driver['shap_value']
        );
    }

    return <<<HTML
    <div class="trbc-prediction">
        <h3>Predicted outcome: {$outcome} ({$confidencePct}% confidence)</h3>
        <table class="trbc-probabilities">
            <thead><tr><th>Outcome</th><th>Probability</th></tr></thead>
            <tbody>
    {$probabilityRows}
            </tbody>
        </table>
        <h4>Top drivers of this prediction</h4>
        <ul class="trbc-explanations">
    {$explanationItems}
        </ul>
        <p class="trbc-model-version"><small>Model version: {$modelVersion}</small></p>
    </div>
    HTML;
}

try {
    $prediction = callPredictService($serviceUrl, $clinicalRecord);
    echo renderPredictionHtml($prediction);
} catch (Throwable $e) {
    echo '<div class="trbc-prediction-error">Prediction unavailable: '
        . htmlspecialchars($e->getMessage())
        . '</div>';
}
