/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam.

    solids4foam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

    solids4foam is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with solids4foam.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "fixedVoltageFvPatchScalarField.H"
#include "addToRunTimeSelectionTable.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "fvcMeshPhi.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

fixedVoltageFvPatchScalarField::fixedVoltageFvPatchScalarField
(
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF
)
:
    fixedValueFvPatchScalarField(p, iF),
    voltageSeries_()
{}


fixedVoltageFvPatchScalarField::fixedVoltageFvPatchScalarField
(
    const fixedVoltageFvPatchScalarField& ptf,
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF,
    const fvPatchFieldMapper& mapper
)
:
    fixedValueFvPatchScalarField(ptf, p, iF, mapper),
    voltageSeries_(ptf.voltageSeries_)
{}


fixedVoltageFvPatchScalarField::fixedVoltageFvPatchScalarField
(
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF,
    const dictionary& dict
)
:
    fixedValueFvPatchScalarField(p, iF, dict),
    voltageSeries_()
{
    // Check if voltage is time-varying
    if (dict.found("voltageSeries"))
    {
        Info<< "voltage is time-varying" << endl;
        voltageSeries_ =
            interpolationTable<scalar>(dict.subDict("voltageSeries"));

        fvPatchField<scalar>::operator==
        (
            voltageSeries_(this->db().time().timeOutputValue())
        );
    }
}

#ifndef OPENFOAM_ORG
fixedVoltageFvPatchScalarField::fixedVoltageFvPatchScalarField
(
    const fixedVoltageFvPatchScalarField& pivpvf
)
:
    fixedValueFvPatchScalarField(pivpvf),
    voltageSeries_(pivpvf.voltageSeries_)
{}
#endif

fixedVoltageFvPatchScalarField::fixedVoltageFvPatchScalarField
(
    const fixedVoltageFvPatchScalarField& pivpvf,
    const DimensionedField<scalar, volMesh>& iF
)
:
    fixedValueFvPatchScalarField(pivpvf, iF),
    voltageSeries_(pivpvf.voltageSeries_)
{}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void fixedVoltageFvPatchScalarField::updateCoeffs()
{
    if (this->updated())
    {
        return;
    }

    if (voltageSeries_.size())
    {
        fvPatchField<scalar>::operator==
        (
            voltageSeries_(db().time().timeOutputValue())
        );
    }

    fixedValueFvPatchScalarField::updateCoeffs();
}


tmp<Foam::Field<scalar> > fixedVoltageFvPatchScalarField::snGrad() const
{
    // Lookup gradient of voltage from the solver
    const fvPatchField<vector>& gradField =
        patch().lookupPatchField<volVectorField, vector>
        (
#ifdef OPENFOAM_NOT_EXTEND
            "grad(" + internalField().name() + ")"
#else
            "grad(" + dimensionedInternalField().name() + ")"
#endif
        );

    // Unit normals
    const vectorField n(patch().nf());

    // Delta vectors
    const vectorField delta(patch().delta());

    // Correction vectors
    const vectorField k((I - sqr(n)) & delta);

    // Correction sngrad
    return
    (
        *this - (patchInternalField() + (k & gradField.patchInternalField()))
    )*patch().deltaCoeffs();
}

tmp<Field<scalar> > fixedVoltageFvPatchScalarField::
gradientBoundaryCoeffs() const
{
    // Lookup gradoent of voltage from the solver
    const fvPatchField<vector>& gradField =
        patch().lookupPatchField<volVectorField, vector>
        (
#ifdef OPENFOAM_NOT_EXTEND
            "grad(" + internalField().name() + ")"
#else
            "grad(" + dimensionedInternalField().name() + ")"
#endif
        );

    // Unit normals
    const vectorField n(patch().nf());

    // Delta vectors
    const vectorField delta(patch().delta());

    // Correction vectors
    const vectorField k((I - sqr(n)) & delta);

    return patch().deltaCoeffs()*(*this - (k & gradField.patchInternalField()));
}

autoPtr<CompactListList<scalar>>
fixedVoltageFvPatchScalarField::evaluateQuadrature
(
    const CompactListList<point>& faceQuadPoints
) const
{
    // faceQuadPoints is list for whole mesh.
    labelList nQpPerFace(this->size(), 0);
    const label start = this->patch().start();

    forAll(nQpPerFace, faceI)
    {
        const label globalFaceID = faceI + start;
        nQpPerFace[faceI] = faceQuadPoints[globalFaceID].size();
    }

    autoPtr<CompactListList<scalar>> tQuadPointsValue
    (
        new CompactListList<scalar>(nQpPerFace)
    );

    // Reference for easier access
    CompactListList<scalar>& quadPointsValue = tQuadPointsValue();

    forAll(*this, faceI)
    {
        // Scalar face value
        const scalar faceValue = (*this)[faceI];
        const label globalFaceID = faceI + start;

        const label nPoints = faceQuadPoints[globalFaceID].size();

        for (label pointI = 0; pointI < nPoints; ++pointI)
        {
            quadPointsValue[faceI][pointI] = faceValue;
        }
    }

    return tQuadPointsValue;
}

void fixedVoltageFvPatchScalarField::write(Ostream& os) const
{
    fixedValueFvPatchScalarField::write(os);
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

makePatchTypeField
(
    fvPatchScalarField,
    fixedVoltageFvPatchScalarField
);

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
