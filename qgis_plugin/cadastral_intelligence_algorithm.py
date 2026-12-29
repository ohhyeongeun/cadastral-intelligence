"""QGIS 3 Processing Toolbox Algorithm for Cadastral Intelligence."""

from __future__ import annotations

import statistics

try:
    from qgis.core import (
        QgsFeature,
        QgsField,
        QgsFields,
        QgsGeometry,
        QgsProcessing,
        QgsProcessingAlgorithm,
        QgsProcessingParameterFeatureSink,
        QgsProcessingParameterFeatureSource,
        QgsProcessingParameterNumber,
        QgsWkbTypes,
    )
    from qgis.PyQt.QtCore import QVariant
except ImportError:
    QgsProcessingAlgorithm = object  # type: ignore


class CadastralIntelligenceAlgorithm(QgsProcessingAlgorithm):
    INPUT_PARCELS = "INPUT_PARCELS"
    INPUT_REG_BUILDINGS = "INPUT_REG_BUILDINGS"
    INPUT_DET_BUILDINGS = "INPUT_DET_BUILDINGS"
    ENCROACH_THRESHOLD = "ENCROACH_THRESHOLD"
    OUTPUT = "OUTPUT"

    def name(self) -> str:
        return "cadastral_intelligence_triage"

    def displayName(self) -> str:
        return "Cadastral Intelligence: Registration-Aware Discrepancy Triage"

    def group(self) -> str:
        return "Cadastral Intelligence"

    def groupId(self) -> str:
        return "cadastral_intelligence"

    def shortHelpString(self) -> str:
        return (
            "Estimates systematic (dx, dy) positional shift between registered "
            "building ledger polygons and AI-detected imagery footprints via robust "
            "median centroid displacement, compensates the shift, and flags true "
            "boundary encroachment candidates for LX field survey."
        )

    def createInstance(self):
        return CadastralIntelligenceAlgorithm()

    def initAlgorithm(self, config=None) -> None:
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_PARCELS,
                "Continuous Cadastral Parcels (연속지적도)",
                [QgsProcessing.TypeVectorPolygon],
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_REG_BUILDINGS,
                "Registered Building Ledger Footprints (건축물대장)",
                [QgsProcessing.TypeVectorPolygon],
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_DET_BUILDINGS,
                "AI-Detected Imagery Building Footprints (항공/위성 탐지)",
                [QgsProcessing.TypeVectorPolygon],
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.ENCROACH_THRESHOLD,
                "Encroachment Area Threshold (sqm)",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=8.0,
                minValue=0.5,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                "Field Survey Candidates (현장조사 후보 필지)",
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        parcels = self.parameterAsSource(parameters, self.INPUT_PARCELS, context)
        reg_b = self.parameterAsSource(parameters, self.INPUT_REG_BUILDINGS, context)
        det_b = self.parameterAsSource(parameters, self.INPUT_DET_BUILDINGS, context)
        thresh = self.parameterAsDouble(parameters, self.ENCROACH_THRESHOLD, context)

        reg_centroids = [f.geometry().centroid().asPoint() for f in reg_b.getFeatures() if not f.geometry().isEmpty()]
        det_feats = [f for f in det_b.getFeatures() if not f.geometry().isEmpty()]
        dxs, dys = [], []
        for rc in reg_centroids:
            best = None
            best_d = 5.0
            for df in det_feats:
                dc = df.geometry().centroid().asPoint()
                d = rc.distance(dc)
                if d < best_d:
                    best_d = d
                    best = dc
            if best is not None:
                dxs.append(best.x() - rc.x())
                dys.append(best.y() - rc.y())

        est_dx = statistics.median(dxs) if dxs else 0.0
        est_dy = statistics.median(dys) if dys else 0.0
        feedback.pushInfo(f"Estimated systematic shift: dx={est_dx:+.3f}m, dy={est_dy:+.3f}m (n={len(dxs)})")

        out_fields = QgsFields(parcels.fields())
        out_fields.append(QgsField("ci_est_dx", QVariant.Double))
        out_fields.append(QgsField("ci_est_dy", QVariant.Double))
        out_fields.append(QgsField("ci_enc_sqm", QVariant.Double))
        out_fields.append(QgsField("ci_survey", QVariant.String))

        sink, dest_id = self.parameterAsSink(
            parameters,
            self.OUTPUT,
            context,
            out_fields,
            QgsWkbTypes.Polygon,
            parcels.sourceCrs(),
        )

        shifted_geoms = []
        for df in det_feats:
            g = QgsGeometry(df.geometry())
            g.translate(-est_dx, -est_dy)
            shifted_geoms.append(g)

        for pf in parcels.getFeatures():
            pg = pf.geometry()
            enc_sqm = 0.0
            for sg in shifted_geoms:
                if sg.intersects(pg):
                    inter = sg.intersection(pg)
                    outside = max(0.0, sg.area() - inter.area())
                    if inter.area() > sg.area() * 0.4:
                        enc_sqm += outside
            tier = "FIELD_SURVEY" if enc_sqm >= thresh else "COMPLIANT"
            nf = QgsFeature(out_fields)
            nf.setGeometry(pg)
            attrs = pf.attributes() + [round(est_dx, 4), round(est_dy, 4), round(enc_sqm, 2), tier]
            nf.setAttributes(attrs)
            sink.addFeature(nf)

        return {self.OUTPUT: dest_id}
