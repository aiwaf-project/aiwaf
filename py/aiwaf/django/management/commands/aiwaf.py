"""Django umbrella command for AIWAF workflows."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "AIWAF management workflows"

    def add_arguments(self, parser):
        subparsers = parser.add_subparsers(dest="subcommand")
        init_parser = subparsers.add_parser("init", help="Generate .aiwaf/paths.json from Django URLConf")
        init_parser.add_argument("--output", default=".aiwaf/paths.json", help="Output manifest path")

    def handle(self, *args, **options):
        if options.get("subcommand") != "init":
            raise CommandError("Usage: python manage.py aiwaf init [--output .aiwaf/paths.json]")

        from aiwaf.core.path_manifest import EmptyManifestError, write_found_manifest
        from aiwaf.django.path_manifest import generate_django_manifest

        output = options.get("output") or ".aiwaf/paths.json"
        from aiwaf.core.route_risks import AuditError

        try:
            manifest = generate_django_manifest(output, audit_source=".", write=False)
            write_found_manifest(manifest, output, "the Django URLconf")
        except (EmptyManifestError, AuditError) as exc:
            raise CommandError(str(exc)) from None
        self.stdout.write(self.style.SUCCESS(f"Generated {output}"))
        self.stdout.write(f"Framework: {manifest['framework']}")
        self.stdout.write(f"Routes: {len(manifest.get('routes', {}))}")
        self.stdout.write(f"Context hash: {manifest['context_hash']}")
        self.stdout.write(f"Policy hash: {manifest.get('policy_hash', '')}")
