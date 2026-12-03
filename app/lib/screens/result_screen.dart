import 'dart:io';

import 'package:flutter/material.dart';

import '../models/prediction.dart';

class ResultScreen extends StatelessWidget {
  const ResultScreen({super.key, required this.image, required this.result});

  final File image;
  final ScanResult result;

  static Color severityColor(String severity) => switch (severity) {
        'none' => const Color(0xFF2E7D32),
        'medium' => const Color(0xFFEF6C00),
        'high' => const Color(0xFFD84315),
        'critical' => const Color(0xFFC62828),
        _ => Colors.blueGrey,
      };

  @override
  Widget build(BuildContext context) {
    final top = result.top;
    final color = severityColor(top.severity);

    return Scaffold(
      body: CustomScrollView(
        slivers: [
          SliverAppBar.large(
            pinned: true,
            expandedHeight: 300,
            backgroundColor: Colors.black,
            foregroundColor: Colors.white,
            flexibleSpace: FlexibleSpaceBar(
              background: Image.file(image, fit: BoxFit.cover),
            ),
          ),
          SliverPadding(
            padding: const EdgeInsets.fromLTRB(16, 20, 16, 32),
            sliver: SliverList.list(
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        top.label,
                        style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                              fontWeight: FontWeight.w700,
                            ),
                      ),
                    ),
                    _SeverityChip(severity: top.severity, color: color),
                  ],
                ),
                const SizedBox(height: 6),
                Text(
                  '${top.confidencePct} confidence · ${result.source}'
                  '${result.latencyMs > 0 ? ' · ${result.latencyMs} ms' : ''}',
                  style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: Colors.black54),
                ),
                if (!top.isConfident) ...[
                  const SizedBox(height: 12),
                  Container(
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: Colors.amber.shade100,
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: const Row(
                      children: [
                        Icon(Icons.warning_amber_rounded, color: Colors.orange),
                        SizedBox(width: 8),
                        Expanded(
                          child: Text(
                            'Low confidence. Retake the photo with a single leaf on a plain background in good light.',
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
                const SizedBox(height: 20),
                _AdviceCard(advice: top.advice, color: color),
                const SizedBox(height: 24),
                Text(
                  'All predictions',
                  style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700),
                ),
                const SizedBox(height: 12),
                ...result.predictions.map((p) => _ConfidenceBar(prediction: p)),
                const SizedBox(height: 24),
                FilledButton.icon(
                  onPressed: () => Navigator.of(context).pop(),
                  icon: const Icon(Icons.camera_alt_outlined),
                  label: const Text('Scan another leaf'),
                ),
                const SizedBox(height: 12),
                Text(
                  'AI guidance only. Confirm treatment with your local agricultural extension office.',
                  textAlign: TextAlign.center,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(color: Colors.black45),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _SeverityChip extends StatelessWidget {
  const _SeverityChip({required this.severity, required this.color});

  final String severity;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      decoration: BoxDecoration(
        color: color.withOpacity(0.12),
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: color.withOpacity(0.4)),
      ),
      child: Text(
        severity.toUpperCase(),
        style: TextStyle(color: color, fontWeight: FontWeight.w700, fontSize: 11, letterSpacing: 0.6),
      ),
    );
  }
}

class _AdviceCard extends StatelessWidget {
  const _AdviceCard({required this.advice, required this.color});

  final String advice;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Card(
      color: Colors.white,
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(Icons.healing_outlined, color: color),
                const SizedBox(width: 8),
                Text(
                  'Recommended action',
                  style: Theme.of(context).textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w700),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Text(advice, style: Theme.of(context).textTheme.bodyMedium?.copyWith(height: 1.45)),
          ],
        ),
      ),
    );
  }
}

class _ConfidenceBar extends StatelessWidget {
  const _ConfidenceBar({required this.prediction});

  final Prediction prediction;

  @override
  Widget build(BuildContext context) {
    final color = ResultScreen.severityColor(prediction.severity);
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  prediction.label,
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
              ),
              Text(prediction.confidencePct, style: TextStyle(color: color, fontWeight: FontWeight.w700)),
            ],
          ),
          const SizedBox(height: 6),
          ClipRRect(
            borderRadius: BorderRadius.circular(999),
            child: LinearProgressIndicator(
              value: prediction.confidence.clamp(0.0, 1.0).toDouble(),
              minHeight: 8,
              backgroundColor: Colors.black12,
              valueColor: AlwaysStoppedAnimation(color),
            ),
          ),
        ],
      ),
    );
  }
}
