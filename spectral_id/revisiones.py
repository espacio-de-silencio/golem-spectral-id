from __future__ import annotations

import numpy as np

from spectral_id import datos

from spectral_id.identificacion import (_binom_sf, _margen_otro_ion, _decidir, _desplazamiento,
                                        _nivel_identificacion, veredicto_hermanas)


def hermanas_que_son_otro_candidato(A_, H_, S_, ctx):
    p, T, res, usar_golem, _b = (ctx.p, ctx.T, ctx.res, ctx.usar_golem, ctx.b)
    if not S_.empty and not H_.empty:
        best1 = (H_[H_.estado != "descartada"].assign(_o=lambda x: x.estado.map({"respaldada": 0, "compatible": 1}))
                 .sort_values(["_o", "puntaje"]).groupby("candidato").first())
        mejor_de = {c: f"{r.ion} {r.wl_lab:.3f}" for c, r in best1.iterrows()}
        ion_de = best1.ion.to_dict()
        for i, e in S_[S_.veredicto == "presente"].iterrows():
            s_e = e.espectrometro
            lam_e = float(e.hermana.split()[-1]) + (_b(s_e) or 0.0)
            cerca = T[(T.espectrometro == s_e) & ((T.nm_medio - lam_e).abs() <= 0.5 * res[s_e])
                      & (T.candidato != e.candidato) & (T.candidato != "")]
            for c2 in cerca.candidato.unique():
                if c2 in ion_de and ion_de[c2] != e.hermana.rsplit(" ", 1)[0]:
                    S_.at[i, "veredicto"] = f"presente, pero ese peak se explica mejor por {mejor_de[c2]} ({c2})"
                    break
        por_clave = "multiplete" in S_ and "multiplete" in H_
        for (cand_id, hyp_id), g in S_.groupby(["candidato", "multiplete" if por_clave else "hipotesis"]):
            herm, p_her, n_pres, n_contr = veredicto_hermanas(g.to_dict("records"), p)
            if por_clave:
                m_ = (H_.candidato == cand_id) & (H_.multiplete == hyp_id)
            else:
                ion_h, wl_hs = hyp_id.rsplit(" ", 1)
                m_ = (H_.candidato == cand_id) & (H_.ion == ion_h) & ((H_.wl_lab - float(wl_hs)).abs() < 5e-4)
            H_.loc[m_, ["hermanas_presentes", "hermanas_contradicen", "p_azar_hermanas", "prueba_hermanas"]] = [n_pres, n_contr, p_her, herm]
        _guia = H_.lineas_guia_faltan.fillna("").astype(str) != "" if "lineas_guia_faltan" in H_ else False
        H_["estado"] = np.where((H_.prueba_plausibilidad == "falla") | (H_.prueba_hermanas == "falla") | _guia, "descartada",
                                np.where(H_.prueba_hermanas == "pasa", "respaldada", "compatible"))
        H_["puntaje"] = (np.log10(H_.p_azar.clip(lower=1e-12)) + np.log10(H_.p_azar_hermanas.astype(float).fillna(1.0).clip(lower=1e-12))
                         + 0.5 * H_.delta_sigma ** 2 / np.log(10) + H_.ajuste_golem)
        orden = {"respaldada": 0, "compatible": 1, "descartada": 2}
        nuevos = []
        for r in A_.itertuples():
            Hd = H_[H_.candidato == r.candidato].assign(_o=lambda x: x.estado.map(orden)).sort_values(["_o", "puntaje"])
            n_resp, n_comp = int((Hd.estado == "respaldada").sum()), int((Hd.estado == "compatible").sum())
            mg = float(Hd[Hd.estado == "respaldada"].puntaje.iloc[1] - Hd.puntaje.iloc[0]) if n_resp > 1 else np.nan
            conocido = (Hd[(Hd.estado == "compatible") & Hd.ion.isin(p.iones_previos)]
                        if p.iones_previos else Hd.iloc[0:0])
            choque = (n_resp >= 1 and not conocido.empty and
                      float(conocido.puntaje.min()) - p.bono_ion_confirmado < float(Hd[Hd.estado == "respaldada"].puntaje.min()))
            resp = Hd[Hd.estado == "respaldada"]
            ab = Hd[(Hd.estado == "compatible") & Hd.nivel_golem.isin(["A", "B"])]
            choque_c = usar_golem and n_resp >= 1 and (resp.nivel_golem == "C").all() and not ab.empty
            if choque:
                k = conocido.sort_values("puntaje").iloc[0]
                est = f"ambigua (respaldada vs. gas declarado {k.ion} {k.wl_lab:.3f})"
            elif choque_c:
                k = ab.sort_values("puntaje").iloc[0]
                est = f"ambigua (respaldada fuera de la lista vs. lista GOLEM {k.ion} {k.wl_lab:.3f}, nivel {k.nivel_golem})"
            elif n_resp == 1:
                est = "asignada"
            elif n_resp > 1 and mg >= p.margen_puntaje:
                est = "asignada (alternativas con evidencia mucho menor)"
            elif n_resp > 1:
                est = f"ambigua ({n_resp} respaldadas)"
            elif n_comp:
                est = "compatible sin verificar"
            else:
                est = "sin asignar"
            top = Hd.head(3)
            nuevos.append(dict(estado=est, mejor=(f"{top.iloc[0].ion} {top.iloc[0].wl_lab:.3f}" if len(top) else ""),
                               alternativas="; ".join(f"{x.ion} {x.wl_lab:.3f} [{x.estado}]" for x in top.iloc[1:].itertuples()),
                               n_respaldadas=n_resp, n_compatibles=n_comp, margen_puntaje=mg))
        for k in ("estado", "mejor", "alternativas", "n_respaldadas", "n_compatibles", "margen_puntaje"):
            A_[k] = [d[k] for d in nuevos]
        H_ = H_.assign(_o=H_.estado.map(orden)).sort_values(["candidato", "_o", "puntaje"]).drop(columns="_o")
    return H_


def degradar_snr_bajo_o_ancho(A_, H_, S_, ctx):
    p = ctx.p
    if not A_.empty:
        bajo = A_.snr_max < p.snr_min_asignar
        ancho = A_.avisos.fillna("").str.contains("más ancho que el instrumento") if p.no_asignar_anchos else False
        m = A_.estado.str.startswith(("asignada", "ambigua")) & (bajo | ancho)
        A_.loc[m, "estado"] = np.where(ancho[m] if not isinstance(ancho, bool) else False,
                                       "compatible (peak más ancho que el instrumento: mezcla o rasgo ancho)",
                                       f"compatible (SNR < {p.snr_min_asignar:g})")


def _curva_irvisuv(cand, ctx, pl):
    if "IRVISUV" not in ctx.RS:
        return None
    C = ctx.cand.set_index("candidato")
    if cand not in C.index:
        return None
    ids = [t.strip() for t in str(C.loc[cand, "trazas"]).split(",") if t.strip()]
    T = ctx.T[ctx.T.traza_id.isin(ids) & (ctx.T.espectrometro == "IRVISUV")]
    if T.empty or (T.n_saturado > 0).any():
        return None
    t = T.sort_values("snr_max").iloc[-1]
    R, SIG = ctx.RS["IRVISUV"]
    px = int(round(float(t.pixel_medio)))
    h = max(1, int(round(0.5 * float(datos.instrument_fwhm_px_local(ctx.data["IRVISUV"], px)))))
    sl = slice(max(px - h, 0), px + h + 1)
    x = np.asarray(R[:, sl], float).sum(1)[pl]
    e = np.sqrt((np.asarray(SIG[:, sl], float) ** 2).sum(1))[pl]
    return x, float(np.nanmax(x / np.maximum(e, 1e-9))), float(t.snr_max)


def ajuste_por_tiempo(A_, H_, ctx):
    from .parametros import TIEMPO
    from .deteccion import plasma_de
    H_["r_tiempo"] = np.nan
    H_["ajuste_tiempo"] = 0.0
    if not TIEMPO["usar"] or "IRVISUV" not in ctx.data or ctx.data["IRVISUV"].spectra is None:
        return H_
    pl = plasma_de(ctx.data, "IRVISUV")
    if pl.sum() < TIEMPO["min_frames"]:
        return H_
    ref = {}
    for r in A_.itertuples():
        if not str(r.estado).startswith(("asignada", "probable")) or not r.mejor:
            continue
        ion, wl = str(r.mejor).rsplit(" ", 1)
        cv = _curva_irvisuv(r.candidato, ctx, pl)
        if cv is None or cv[2] < TIEMPO["snr_min_ref"]:
            continue
        ref.setdefault(ion, []).append((cv[2], float(wl), r.candidato, cv[0]))
    if not ref:
        return H_
    pendientes = set(A_[~A_.estado.str.startswith(("asignada", "ambigua", "compatible (", "probable"))].candidato)
    for c in pendientes:
        Hc = H_[(H_.candidato == c) & (H_.estado == "compatible")]
        if Hc.empty:
            continue
        cv = _curva_irvisuv(c, ctx, pl)
        if cv is None or cv[1] < TIEMPO["snr_min_cand"] or np.std(cv[0]) <= 0:
            continue
        for i, h in Hc.iterrows():
            rr = [x for x in ref.get(h.ion, []) if x[2] != c and abs(x[1] - float(h.wl_lab)) > TIEMPO["sep_min_nm"]]
            if not rr:
                continue
            x = max(rr)[3]
            if np.std(x) <= 0:
                continue
            rv = float(np.corrcoef(cv[0], x)[0, 1])
            H_.at[i, "r_tiempo"] = rv
            H_.at[i, "ajuste_tiempo"] = (-TIEMPO["bono"] if rv >= TIEMPO["r_alto"] else
                                         TIEMPO["castigo"] if rv < TIEMPO["r_bajo"] else 0.0)
    return H_


def segunda_pasada_iones_del_shot(A_, H_, S_, ctx):
    p, usar_golem, fino_de = (ctx.p, ctx.usar_golem, ctx.fino_de)
    iones_conf = []
    if not A_.empty and not H_.empty:
        asg = A_[A_.estado.str.startswith("asignada")]
        cnt = asg.mejor.str.rsplit(" ", n=1).str[0].value_counts()
        iones_conf = sorted(set(cnt[cnt >= p.min_lineas_ion_confirmado].index.tolist()) | set(p.iones_previos))
        frec = set(getattr(p, "iones_frecuentes", ())) - set(iones_conf)
        H_["ion_frecuente_golem"] = H_.ion.isin(frec)
        gas_c = set(H_[(H_.estado != "descartada") & H_.ion.isin(set(p.iones_previos))].candidato)
        H_.loc[H_.candidato.isin(gas_c), "ion_frecuente_golem"] = False
        H_["ion_confirmado_en_shot"] = H_.ion.isin(iones_conf) | H_.ion_frecuente_golem
        H_["puntaje_shot"] = (H_.puntaje - p.bono_ion_confirmado * H_.ion.isin(iones_conf)
                              - getattr(p, "bono_ion_frecuente", 0.0) * H_.ion_frecuente_golem)
        H_["r_tiempo"] = np.nan
        H_["ajuste_tiempo"] = 0.0
        soporte = {}
        if p.decisiones_robustas:
            for r in A_.itertuples():
                Hc_ = H_[(H_.candidato == r.candidato) & (H_.estado != "descartada")]
                if Hc_.empty: continue
                if r.estado.startswith("asignada"):
                    t_ = Hc_.sort_values("puntaje_shot").iloc[0]
                    soporte.setdefault(t_.ion, []).append((float(t_.wl_lab), r.candidato))
                elif "," in str(r.espectrometros):
                    Hev_ = Hc_.assign(_ev=Hc_.puntaje_shot - Hc_.ajuste_golem.fillna(0.0)).sort_values("_ev")
                    if _margen_otro_ion(Hev_, "_ev") >= p.margen_evidencia:
                        soporte.setdefault(Hev_.iloc[0].ion, []).append((float(Hev_.iloc[0].wl_lab), r.candidato))
        def _decidir_todos(mantener):
            nuevos = []
            for r in A_.itertuples():
                if r.estado.startswith(mantener):
                    nuevos.append((r.estado, r.mejor))
                    continue
                Hc = H_[(H_.candidato == r.candidato) & (H_.estado == "compatible")].sort_values("puntaje_shot")
                if Hc.empty:
                    nuevos.append((r.estado, r.mejor))
                    continue
                est0, mejor = _decidir(Hc, "puntaje_shot", usar_golem, p)
                if p.decisiones_robustas and est0.startswith("probable"):
                    top = Hc.sort_values("puntaje_shot").iloc[0]
                    otra = [c_ for wl_, c_ in soporte.get(top.ion, []) if c_ != r.candidato and abs(wl_ - float(top.wl_lab)) > 1.0]
                    indep = ((float(top.get("hermanas_presentes", 0) or 0) > 0) or ("," in str(r.espectrometros)) or bool(otra)
                             or r.candidato in fino_de)
                    Hev = Hc.assign(_ev=Hc.puntaje_shot - Hc.ajuste_golem.fillna(0.0))
                    mg_ev = _margen_otro_ion(Hev, "_ev")
                    top_ev = Hev.sort_values("_ev").iloc[0]
                    sin_aporte = (usar_golem and est0 == "probable (línea oficial GOLEM)" and not indep
                                  and (mg_ev < p.margen_evidencia or top_ev.ion != top.ion))
                    fragil = []
                    if "sigma_obs_nm" in Hc and Hc.sigma_obs_nm.notna().all():
                        for d in (+_desplazamiento(p, Hc), -_desplazamiento(p, Hc)):
                            z0 = Hc.delta_sigma.astype(float); z1 = (Hc.delta_nm.astype(float) + d) / Hc.sigma_obs_nm.astype(float)
                            Hs = Hc.assign(_p=Hc.puntaje_shot + 0.5 * (z1 ** 2 - z0 ** 2) / np.log(10))
                            e1, m1 = _decidir(Hs, "_p", usar_golem, p)
                            if e1 != est0 or m1 != mejor:
                                fragil.append(f"{d:+.2f} nm → {m1 if m1 != mejor else e1.split(' (')[0]}")
                    if sin_aporte:
                        nuevos.append((f"compatible, {len(Hc)} opciones (decisión solo por la lista GOLEM: la evidencia física "
                                       f"da {mg_ev:+.2f} a favor, se pide {p.margen_evidencia:g})", mejor))
                    elif fragil:
                        nuevos.append((f"compatible, {len(Hc)} opciones (decisión frágil: cambia si λ se corre "
                                       f"{'; '.join(fragil)})", mejor))
                    else:
                        nuevos.append((est0, mejor))
                else:
                    nuevos.append((est0, mejor))
            return nuevos
        nuevos = _decidir_todos(("asignada", "ambigua", "compatible ("))
        A_["estado"] = [e for e, _ in nuevos]
        A_["mejor"] = [m for _, m in nuevos]
        from .parametros import TIEMPO
        if TIEMPO["usar"]:
            ajuste_por_tiempo(A_, H_, ctx)
            if (H_.ajuste_tiempo != 0).any():
                H_["puntaje_shot"] = H_.puntaje_shot + H_.ajuste_tiempo
                nuevos = _decidir_todos(("asignada", "ambigua", "compatible (", "probable"))
        A_["estado"] = [e for e, _ in nuevos]
        A_["mejor"] = [m for _, m in nuevos]
    return iones_conf


def no_asignar_anchos(A_, H_, S_, ctx):
    if not A_.empty and "ancho_excesivo" in A_:
        m_ = A_.ancho_excesivo.astype(bool) & ~A_.estado.str.startswith(("sin asignar",))
        A_.loc[m_, "estado"] = "mezcla o banda (no se asigna)"


def no_decidir_1frame(A_, H_, S_, ctx):
    p = ctx.p
    if not A_.empty and p.evaluar_dudosas_1frame and "categoria_2c" in A_:
        m1 = A_.categoria_2c.astype(str).str.startswith("dudosa (1 frame") & (A_.estado.str.startswith(("asignada", "probable", "ambigua"))
                                                                          | A_.estado.str.contains("decisión frágil|decisión solo por la lista", regex=True))
        A_.loc[m1, "estado"] = "compatible (1 frame: se muestra pero no se decide)"


def snr_minimo_probable(A_, H_, S_, ctx):
    p = ctx.p
    xm = getattr(p, "snr_min_sin_multiplete", 0.0)
    if not A_.empty and xm:
        mm = (A_.snr_max < xm) & A_.estado.str.startswith("probable (sin prueba de multiplete")
        A_.loc[mm, "estado"] = f"compatible (SNR < {xm:g}, sin prueba de multiplete)"
    if not A_.empty and p.snr_min_probable:
        mb = (A_.snr_max < p.snr_min_probable) & A_.estado.str.startswith("probable")
        A_.loc[mb, "estado"] = f"compatible (SNR < {p.snr_min_probable:g})"


def no_decidir_sin_respaldo_del_cruce(A_, H_, S_, ctx):
    p = ctx.p
    if not A_.empty and p.no_decidir_categorias and "categoria_2c" in A_:
        m2 = (A_.categoria_2c.astype(str).isin(p.no_decidir_categorias)
              & A_.estado.str.startswith(("asignada", "probable", "ambigua")))
        A_.loc[m2, "estado"] = "compatible (el cruce no la respalda: curvas distintas y otro espectrómetro no la ve)"


def no_decidir_sin_gA(A_, H_, S_, ctx):
    if not A_.empty and not H_.empty and "gA" in H_:
        sin_gA = set()
        for r in A_[A_.estado.str.startswith(("asignada", "probable", "ambigua"))].itertuples():
            ion_, _, wl_ = str(r.mejor).rpartition(" ")
            h_ = H_[(H_.candidato == r.candidato) & (H_.ion == ion_) & ((H_.wl_lab - float(wl_ or "nan")).abs() < 5e-4)]
            if len(h_) and not np.isfinite(float(h_.gA.iloc[0])):
                sin_gA.add(r.candidato)
        m3 = A_.candidato.isin(sin_gA)
        A_.loc[m3, "estado"] = "compatible (sin probabilidad de transición en la base: no se puede comprobar)"


def nivel_golem_de_la_mejor(A_, H_, S_, ctx):
    if not A_.empty and not H_.empty and "nivel_golem" in H_:
        k_ = (H_.candidato + "|" + H_.ion + " " + H_.wl_lab.map(lambda v: f"{v:.3f}"))
        Hk = H_.assign(_k=k_).drop_duplicates("_k", keep="first")
        mapa = dict(zip(Hk._k, Hk.nivel_golem, strict=True))
        ref = dict(zip(Hk._k, Hk.linea_golem, strict=True))
        cm = list(zip(A_.candidato, A_.mejor.fillna(""), strict=True))
        A_["nivel_golem"] = [mapa.get(f"{c}|{m}", "") for c, m in cm]
        A_["linea_golem"] = [ref.get(f"{c}|{m}", "") for c, m in cm]


def nivel_de_identificacion(A_, H_, S_, ctx):
    p = ctx.p
    if not A_.empty:
        niv = [_nivel_identificacion(r, H_, p) for r in A_.itertuples()]
        A_["nivel"] = [x[0] for x in niv]
        A_["identificacion"] = [x[1] for x in niv]
        A_["iones_posibles"] = [x[2] for x in niv]
        def _fiab(nv, ident):
            if nv not in ("ion", "grupo") or not isinstance(ident, str):
                return "", ""
            iones = [t.strip() for t in ident.split(" / ")] if nv == "grupo" else [" ".join(ident.split()[:2])]
            if iones and all(i.endswith("*") for i in iones):
                return "poco fiable", "todos los iones que quedan están fuera de la lista de lo esperable en GOLEM (*)"
            return "", ""
        fb = [_fiab(n_, i_) for n_, i_ in zip(A_["nivel"], A_["identificacion"], strict=True)]
        A_["fiabilidad"] = [x[0] for x in fb]
        A_["motivo_fiabilidad"] = [x[1] for x in fb]


