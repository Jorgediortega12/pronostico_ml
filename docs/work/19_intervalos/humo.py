"""Humo de intervalo_confianza contra la BD local: ids 1-4, 2026 y 2027, flag on/off. No imprime credenciales."""
import contextlib, io, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from training.common.config import database_url
from api.config.schemas import ForecastSchema
from api.services.forecast import ForecastService

Session = sessionmaker(bind=create_engine(database_url()))


def run(mid, start, end, flag):
    os.environ["FORECAST_INTERVALOS"] = "on" if flag else "off"
    db = Session()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return ForecastService().predict(ForecastSchema(id=mid, user_id=1, session_id=1, start_date=start, end_date=end), db)
    finally:
        db.close()


if __name__ == "__main__":
    for rng in (("2026-01-01", "2026-12-31"), ("2027-01-01", "2027-12-31")):
        for mid in (1, 2, 3, 4):
            on, off = run(mid, *rng, True), run(mid, *rng, False)
            ic = on.get("intervalo_confianza")
            same = json.dumps({k: v for k, v in on.items() if k != "intervalo_confianza"}, sort_keys=True, default=str) == \
                json.dumps(off, sort_keys=True, default=str)
            print(f"\nid={mid} {rng[0][:4]} off_sin_campo={'intervalo_confianza' not in off} resto_identico={same}")
            if ic is None:
                print("  SIN intervalo", on.get("status"), on.get("message")); continue
            json.dumps(ic, allow_nan=False)
            f = on["monthly_predictions"]["fechas"]; v = on["monthly_predictions"]["valores_pronostico"]
            r = on["monthly_predictions"]["valores_reales"]
            print("  largo", len(ic["horizonte"]), len(f), "nivel", ic["nivel"])
            for i in (0, 2, 3, 5, 6, 11):
                print(f"  {f[i]} h={ic['horizonte'][i]} inf={ic['rel_inferior'][i]:+.4f} sup={ic['rel_superior'][i]:+.4f} pron={v[i]:.0f} real={'-' if r[i] is None else format(r[i],'.0f')}")
            if rng[0][:4] == "2026" and mid == 4:
                print("  muestra metodo:", ic["metodo"]); print("  aviso:", ic["aviso"])
