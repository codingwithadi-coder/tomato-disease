import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

import '../config.dart';
import '../models/prediction.dart';

/// Talks to the FastAPI backend (server-side inference fallback).
class ApiService {
  const ApiService({this.baseUrl = AppConfig.apiBaseUrl});

  final String baseUrl;

  Future<bool> health() async {
    try {
      final res = await http
          .get(Uri.parse('$baseUrl/health'))
          .timeout(const Duration(seconds: 5));
      return res.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  Future<ScanResult> predict(File file, {int topK = AppConfig.topK}) async {
    final request = http.MultipartRequest(
      'POST',
      Uri.parse('$baseUrl/predict?top_k=$topK'),
    );
    request.files.add(await http.MultipartFile.fromPath('file', file.path));

    final streamed = await request.send().timeout(const Duration(seconds: 30));
    final body = await streamed.stream.bytesToString();

    if (streamed.statusCode != 200) {
      throw HttpException('Server error ${streamed.statusCode}: $body');
    }

    final json = jsonDecode(body) as Map<String, dynamic>;
    return ScanResult.fromJson(json, source: 'server');
  }
}
